"""추첨기 버릇 감시(src/core/ball_bias.py): 고르게 뽑으면 조용하고, 흠을 심으면 울려 그 번호를 더 남기는지."""

from itertools import combinations
import json
import os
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
    for seed in range(6):
        found = ball_bias.measure(draws(700, seed))
        assert not found["on"] and found["peak"] < found["limit"] and found["chance"] < 0.2
    nothing = ball_bias.measure([])
    assert not nothing["on"] and nothing["chance"] < 0.01 and not nothing["weights"].any()


@pytest.mark.unit
def test_flawed_draws_ring_and_point_at_the_heavy_numbers():
    fair = draws(300, 3)
    found = ball_bias.measure(np.vstack([fair, draws(300, 4, HEAVY)]))
    assert found["on"] and found["chance"] > 0.9 and set(np.argsort(-found["weights"])[:7] + 1) <= set(range(35, 46))
    assert found["weights"][36:].mean() - found["weights"][:36].mean() > 0.15
    six_only = [(*row[:6], 0) for row in draws(500, 5, HEAVY).tolist()]  # 보너스를 모르는 기록도 잰다.
    assert ball_bias.measure(six_only)["on"]


@pytest.mark.unit
def test_the_numbers_match_a_second_program():
    """docs/BALL_BIAS.md 만 보고 따로 짠 느린 셈이 낸 값이다. 추첨기 몫, 누적 자리, 사라질 가능성 가운데 하나만 틀려도 어긋난다."""
    rows = [(*row[:6], 0) if i % 9 == 4 else tuple(row) for i, row in enumerate(draws(120, 31, HEAVY).tolist())]
    for rounds, value, chance in ((45, 5.30750954347505, 0.01838527432744), (120, 6.83369362588633, 0.08278763224627)):
        found = ball_bias.measure(rows[:rounds])
        assert (found["value"], found["chance"]) == pytest.approx((value, chance), rel=1e-9)


@pytest.mark.unit
def test_the_watch_goes_quiet_after_the_flaw_is_gone():
    history = np.vstack([draws(400, 13, HEAVY), draws(300, 14)])
    chance = [ball_bias.measure(history[:rounds])["chance"] for rounds in (400, 700)]
    assert chance[0] > 0.9 and chance[1] < 0.1
    fading = ball_bias.measure(history[:500])  # R 이 아직 문턱보다 커도, 흠이 사라졌다고 보는 쪽이 더 그럴듯해지면 꺼진다.
    assert not fading["on"] and fading["value"] > fading["limit"]


@pytest.mark.unit
def test_a_flaw_in_one_machine_counts_only_when_it_is_used():
    """추첨기 한 대에만 흠이 있으면 그 추첨기를 쓰는 회차에만 기울인다."""
    rounds = range(ball_bias.FIRST, ball_bias.FIRST + 500)
    used = np.array([ball_bias.machine(r) for r in rounds])
    history = np.where((used == 2)[:, None], draws(500, 21, np.where(np.arange(45) < 10, 0.4, 1.0)), draws(500, 22))
    turns = np.flatnonzero(np.diff(used))[-3:] + 1  # 달이 바뀌어 추첨기를 바꾸는 회차. 바로 앞 회차와 쓰는 추첨기가 다르다.
    chance = {used[until]: ball_bias.measure(history[:until])["chance"] for until in turns}
    assert set(chance) == {1, 2, 3} and chance[2] > 0.9 and max(chance[1], chance[3]) < 0.1


@pytest.mark.unit
def test_machines_take_turns_by_the_month():
    assert [ball_bias.machine(r) for r in (733, 739, 740, 835, 836, 1256, 1257, 1261, 1262)] == [3, 3, 1, 2, 3, 3, 1, 1, 2]
    assert [ball_bias.machine(r) for r in (995, 996, 1001, 1009, 1118, 1119)] == [3, 2, 3, 1, 3, 2]  # 차례를 벗어난 회차


@pytest.mark.unit
def test_less_extreme_tickets_stay_when_the_numbers_weigh_the_same(monkeypatch):
    monkeypatch.setattr(ball_bias, "KEEP", 50)
    common, tickets = np.random.default_rng(3).random(300).astype(np.float32), draws(300, 2)[:, :6]
    weights = np.where(np.arange(45) < 10, 0.3, 0.0)
    low = (tickets <= 10).sum(axis=1)
    kept = ball_bias.likely(tickets, common, weights)
    assert len(kept) == 50 and low[kept].min() >= np.sort(low)[-60] and common[kept].mean() > common[low >= low[kept].min()].mean()
    assert ball_bias.likely(tickets[:50], common[:50], weights).tolist() == list(range(50))


@pytest.mark.unit
def test_colors_follow_the_real_balls():
    for number in range(1, 46):  # 노랑 1~10, 파랑 11~20, 빨강 21~30, 검정 31~40, 초록 41~45
        assert ball_bias._PAINT[:, number - 1].tolist() == [float(color == (number - 1) // 10) for color in range(5)]


@pytest.fixture
def pool_of(monkeypatch, tmp_path):
    """당첨 기록으로 후보를 만든다. 조합은 6천 개뿐이고 1,000개를 남긴다."""
    tickets = np.unique(np.sort(draws(6000, 9)[:, :6], axis=1), axis=0).astype(np.int8)
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", classmethod(lambda cls: tickets))
    monkeypatch.setattr(ball_bias, "FIRST", 1)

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


FAIR = draws(450, 6)
FLAWED = np.vstack([draws(150, 7), draws(300, 8, HEAVY)])


@pytest.mark.unit
def test_a_ringing_watch_leaves_the_pool_and_turns_the_tickets(pool_of, monkeypatch):
    real = ball_bias.measure
    quiet, ringing = pool_of(FAIR), pool_of(FLAWED)
    assert quiet._tilt == 0 and ringing._tilt == 1
    monkeypatch.setattr(ball_bias, "measure", lambda rows: {**real(rows), "on": False, "chance": 0.3})
    usual = pool_of(FLAWED)
    assert usual._tilt == pytest.approx(0.36) and np.array_equal(usual._pool_combos, ringing._pool_combos) and len(usual._pool_combos) == 1000
    monkeypatch.setattr(ball_bias, "measure", lambda rows: {**real(rows), "on": False, "chance": 0.049})
    assert pool_of(FLAWED)._tilt == 0  # 이만한 가능성은 우연으로 본다.


@pytest.mark.unit
def test_the_notice_follows_the_watches(pool_of, monkeypatch, tmp_path):
    """당첨번호가 그대로여도 방송이 울리면 후보의 요약을 새로 적는다. 가능성이 낮아 조금만 기울일 때는 알리지 않는다."""
    def notice(on, chance):
        real = ball_bias.measure
        monkeypatch.setattr("src.core.broadcast_watch.measure", lambda until=None: {
            "on": on, "value": None, "weights": np.linspace(-0.3, 0.3, 45)})
        with monkeypatch.context() as patch:
            patch.setattr(ball_bias, "measure", lambda rows: {**real(rows), "on": False, "chance": chance})
            predictor = pool_of(FAIR)
        newest = max((tmp_path / "cache").glob("*.npz"), key=os.path.getmtime)
        with np.load(newest) as saved:
            return predictor._tilt, len(json.loads(str(saved["diagnostics"]))["uneven"])

    assert [notice(*case) for case in ((False, 0.01), (False, 0.1), (False, 0.3), (True, 0.01))] == [
        (0, 0), (pytest.approx(0.04), 0), (pytest.approx(0.36), 10), (1, 10)]


@pytest.mark.unit
def test_two_watches_on_the_same_flaw_count_it_once(pool_of, monkeypatch):
    """번호 기록과 방송이 같은 흠으로 함께 울리면 무게를 더하지 않는다. 더하면 흠이 두 배로 보인다."""
    one = pool_of(FLAWED)
    filmed = lambda weights: monkeypatch.setattr(  # noqa: E731
        "src.core.broadcast_watch.measure", lambda until=None: {"on": True, "value": None, "weights": weights})
    filmed(one._lean)
    assert np.allclose(pool_of(FLAWED)._lean, one._lean)
    filmed(one._lean * 0)
    assert np.allclose(pool_of(FLAWED)._lean, one._lean / 2)
    alone = pool_of(FAIR)  # 번호 기록이 조용해도 방송이 울리면 그 무게로 기울인다.
    assert alone._tilt == 1 and not alone._lean.any()


@pytest.mark.unit
def test_only_known_draws_of_the_present_machine_are_used(pool_of, monkeypatch):
    tilt = lambda *args, **options: pool_of(*args, force=True, **options)._tilt  # noqa: E731
    assert tilt(np.vstack([FAIR, draws(300, 8, HEAVY)]), until=450) == 0  # 뒤 회차가 DB 에 있어도 보지 않는다.
    assert tilt(FLAWED, bonus=False) > 0.5  # 보너스를 모르는 회차는 여섯 개로 잰다.
    assert tilt(FLAWED, scoring_method="tail_group_max") > 0.5
    monkeypatch.setattr(ball_bias, "FIRST", 451)
    assert tilt(np.vstack([FLAWED, FAIR[:30]])) == 0  # 예전 기계에만 있던 흠은 무시한다.
