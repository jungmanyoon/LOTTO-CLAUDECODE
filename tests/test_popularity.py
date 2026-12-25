"""사람들이 많이 사는 조합(몰림) 추정, 그 저장, 예측에서의 사용에 대한 시험."""
import json
import sqlite3
from math import comb

import numpy as np
import pytest

from src.core import popularity
from src.core.diversity_selector import SHARED_PRIZE_DRAWS, least_shared
from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor
from src.core.prize_probability import portfolio_probability


def model(until=1255, **groups):
    """묶음별 계수를 적어 만든 모형. 적지 않은 묶음은 0이다."""
    values = []
    for name, size in popularity.GROUPS:
        values += list(groups.get(name, [0.0] * size))
    return {"trained_from": 262, "trained_until": until, "rounds": 10, "constant": 1.0, "coefficients": values}


def numbers_model(until=1255, **weights):
    return model(until, number=[weights.get(f"n{n}", 0.0) for n in range(1, 46)])


def random_tickets(count, seed=0):
    return np.sort(np.random.default_rng(seed).random((count, 45)).argsort(axis=1)[:, :6] + 1, axis=1).astype(np.int8)


def test_shapes_match_a_hand_count():
    codes, gaps = popularity._shapes(np.array(
        [[1, 2, 3, 10, 17, 45], [4, 14, 16, 23, 31, 45], [5, 10, 15, 20, 25, 30]], dtype=np.int8))
    first = [int(code[0]) for code in codes]
    # 12 이하 4개, 이웃 2쌍, 합 78, 가로줄 4개, 같은 세로줄 4개(3, 10, 17, 45), 끝수 모두 다름, 1-2-3 같은 간격 3개
    assert first == [4, 2, 1, 4, 4, 1, 3]
    assert [int(gap[0]) for gap in gaps] == [1, 2, 1]
    # 16, 23과 31, 45가 각각 같은 세로줄이고 4, 14가 끝수 4로 같다. 14-16은 2, 16-23은 7, 23-31은 8 차이다.
    assert [int(code[1]) for code in codes] == [1, 0, 4, 6, 2, 2, 2]
    assert [int(gap[1]) for gap in gaps] == [1, 1, 1]
    assert int(codes[-1][2]) == 6 and int(codes[-2][2]) == 3  # 간격 5가 여섯 개 이어지고 끝수 0과 5가 세 개씩이다.


def test_crowding_adds_each_part_and_never_falls_below_the_automatic_share():
    neighbors = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    value = popularity.crowding([[3, 2, 1, 10, 17, 45]], model(neighbors=neighbors, gaps=[0.1, 0.01, 0.001]))
    assert value[0] == pytest.approx(1 + 0.4 + 0.1 + 0.02 + 0.001)  # 순서가 섞여 들어와도 같다.
    assert popularity.crowding([[1, 2, 3, 4, 5, 6]], numbers_model(n1=-0.9))[0] == pytest.approx(popularity.AUTO_FLOOR)


def test_tier_tickets_are_the_combinations_that_win_that_rank():
    drawn, bonus = [4, 14, 16, 23, 31, 45], 27
    second, third, fourth, fifth = popularity.tier_tickets(drawn, bonus)
    assert [len(t) for t in (second, third, fourth)] == [6, 228, comb(6, 4) * comb(39, 2)]
    assert popularity.TIER_CHANCE * comb(45, 6) == pytest.approx([6, 228, 11115, 182780])
    assert len(fifth) == pytest.approx(comb(6, 3) * comb(39, 3) / 9, rel=0.01)
    for tickets, matches in ((second, 5), (third, 5), (fourth, 4), (fifth, 3)):
        assert (np.isin(tickets, drawn).sum(axis=1) == matches).all()
        assert (np.diff(tickets, axis=1) > 0).all() and len(np.unique(tickets, axis=0)) == len(tickets)
    assert (second == bonus).any(axis=1).all() and not (third == bonus).any()
    # 5등 표본에서도 번호마다 들어가는 비율이 전체 5등 조합과 거의 같다.
    share = popularity._means(fifth)[:45]
    assert share[np.array(drawn) - 1] == pytest.approx(0.5, abs=0.01)
    assert np.delete(share, np.array(drawn) - 1) == pytest.approx(3 / 39, abs=0.01)


@pytest.fixture(scope="module")
def made_up_rounds():
    """7번이 든 조합은 많이, 29번이 든 조합은 적게 팔리는 가상의 회차 160개(시험 전용)."""
    truth = numbers_model(n7=0.30, n29=-0.20)
    truth["constant"] = 1 - (0.30 - 0.20) * 6 / 45
    generator = np.random.default_rng(1)
    numbers, games = random_tickets(160, seed=2), np.full(160, 1.2e8)
    bonus = np.array([generator.choice(np.setdiff1d(np.arange(1, 46), row)) for row in numbers])
    winners = np.array([[generator.poisson(game * chance * popularity.crowding(tickets, truth).mean())
                         for tickets, chance in zip(popularity.tier_tickets(row, extra), popularity.TIER_CHANCE)]
                        for row, extra, game in zip(numbers, bonus, games)], dtype=float)
    return {"round": np.arange(262, 422), "numbers": numbers, "bonus": bonus, "winners": winners, "games": games}


def test_training_finds_which_numbers_people_buy(made_up_rounds, monkeypatch):
    from src.core.extremeness_scorer import ExtremenessScorer

    monkeypatch.setattr(ExtremenessScorer, "all_combinations", classmethod(lambda cls: random_tickets(60_000, seed=3)))
    monkeypatch.setattr(popularity.fast, "native", None)  # Rust 는 늘 814만 조합을 모두 센다. 같은 답인지는 test_fast.py 가 본다.
    learned = popularity.fit(*popularity.measure(made_up_rounds), made_up_rounds)
    assert (learned["trained_from"], learned["trained_until"], learned["rounds"]) == (262, 421, 160)
    weights = np.array(learned["coefficients"][:45])
    assert weights.argmax() == 6 and weights.argmin() == 28
    tickets = random_tickets(3000, seed=4)
    truth = np.where((tickets == 7).any(axis=1), 0.3, 0) - np.where((tickets == 29).any(axis=1), 0.2, 0)
    guess = popularity.crowding(tickets, learned)
    assert np.corrcoef(truth, guess)[0, 1] > 0.9
    assert guess.mean() == pytest.approx(1, abs=0.02)


def test_saved_model_is_used_only_when_it_is_sound_and_not_from_the_future(tmp_path, caplog):
    path = tmp_path / "popularity_model.json"
    assert popularity.load_model(path=str(path)) is None
    path.write_text(json.dumps(model(until=1255)), encoding="utf-8")
    assert popularity.load_model(cutoff=1255, path=str(path))["trained_until"] == 1255
    assert popularity.load_model(cutoff=1254, path=str(path)) is None
    for broken in ("{", "[]", json.dumps({**model(), "coefficients": [0.0]}),
                   json.dumps({**model(), "constant": float("nan")}), json.dumps({**model(), "trained_until": "1255"}),
                   json.dumps({**model(), "rounds": None})):
        path.write_text(broken, encoding="utf-8")
        assert popularity.load_model(path=str(path)) is None
    assert "읽지 못해" in caplog.text


@pytest.fixture
def lotto_db(tmp_path):
    path = tmp_path / "lotto.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE lotto_numbers (round INTEGER, numbers TEXT, bonus_number INTEGER)")
        conn.execute("CREATE TABLE lotto_statistics (round INTEGER, first_winners, second_winners, third_winners, third_prize, "
                     "fourth_winners, fifth_winners, total_sales)")
    return path


def add_round(path, number, third_prize=1500000, fourth=160000):
    with sqlite3.connect(path) as conn:
        conn.execute("INSERT INTO lotto_numbers VALUES (?, '4,14,16,23,31,45', 27)", (number,))
        conn.execute("INSERT INTO lotto_statistics VALUES (?, 14, 80, 3000, ?, ?, 2700000, 120000000000)",
                     (number, third_prize, fourth))


def test_model_is_learned_again_only_after_a_round_with_complete_statistics(lotto_db, tmp_path, monkeypatch):
    path, learned = tmp_path / "model.json", []

    def fit(rows):
        learned.append(rows["round"].tolist())
        assert rows["numbers"][0].tolist() == [4, 14, 16, 23, 31, 45] and rows["bonus"][0] == 27
        assert rows["winners"][0].tolist() == [80, 3000, 160000, 2700000] and rows["games"][0] == 1.2e8
        return {**model(until=int(rows["round"][-1])), "rounds": len(rows["round"])}

    monkeypatch.setattr(popularity, "measure", lambda rows: (rows,))
    monkeypatch.setattr(popularity, "fit", lambda measured, rows: fit(rows))
    with pytest.raises(ValueError, match="당첨 통계가 없습니다"):
        popularity.update_model(str(lotto_db), str(path))
    for number in (261, 262, 263):
        add_round(lotto_db, number)
    add_round(lotto_db, 264, third_prize=0)  # 아직 당첨금이 게시되지 않은 회차
    add_round(lotto_db, 266, fourth=0)  # 등수별 당첨 게임 수가 덜 게시된 회차
    assert popularity.update_model(str(lotto_db), str(path))["trained_until"] == 263
    assert popularity.update_model(str(lotto_db), str(path))["trained_until"] == 263
    assert learned == [[262, 263]]
    add_round(lotto_db, 265)
    assert popularity.update_model(str(lotto_db), str(path))["trained_until"] == 265
    assert learned[-1] == [262, 263, 265] and json.loads(path.read_text(encoding="utf-8"))["trained_until"] == 265
    late = {**json.loads(path.read_text(encoding="utf-8")), "rounds": 2}  # 가운데 회차의 통계가 뒤늦게 채워졌다.
    path.write_text(json.dumps(late), encoding="utf-8")
    assert popularity.update_model(str(lotto_db), str(path))["rounds"] != 2 and learned[-1] == [262, 263, 265]
    # 통계가 사라져 회차가 줄면 배운 모형을 덮어쓰지 않는다.
    with sqlite3.connect(lotto_db) as conn:
        conn.execute("DELETE FROM lotto_statistics WHERE round < 265")
    add_round(lotto_db, 267)
    path.write_text(json.dumps({**model(until=265), "rounds": 3}), encoding="utf-8")
    with pytest.raises(ValueError, match="다시 배우지 않습니다"):
        popularity.update_model(str(lotto_db), str(path))
    assert json.loads(path.read_text(encoding="utf-8"))["trained_until"] == 265


class Draws:
    def get_all_numbers(self):
        return [(r, "4,14,16,23,31,45", "2026-01-03") for r in range(1, 41)]


@pytest.fixture
def predictor(monkeypatch):
    made = ExtremenessPoolPredictor(Draws(), target_K=2000)
    made._pool_combos = np.unique(random_tickets(2000, seed=5), axis=0)
    made._pool_quality = np.random.default_rng(6).random(len(made._pool_combos)).astype(np.float32)
    made._train_until = 1255
    return made


def test_a_long_list_leans_to_the_tickets_people_buy_less(predictor, monkeypatch):
    crowded = numbers_model(**{f"n{n}": 0.01 * n for n in range(1, 46)})
    asked = []
    monkeypatch.setattr(popularity, "load_model", lambda cutoff: asked.append(cutoff) or crowded)
    pool = {tuple(row) for row in predictor._pool_combos.tolist()}
    before = random_tickets(ExtremenessPoolPredictor.QUIET_FROM, seed=9).tolist()  # 이만큼 나간 뒤에는 몰림을 다 쳐준다.

    def issue(power):
        monkeypatch.setattr(ExtremenessPoolPredictor, "QUIET_POWER", power)
        issued = []
        for seed in range(6):
            issued += [tuple(p["numbers"]) for p in predictor.predict(num_sets=5, seed=seed, prior_tickets=before + issued)]
        assert len(set(issued)) == 30 and set(issued) <= pool
        return popularity.crowding(issued, crowded).mean()

    everyone = popularity.crowding(predictor._pool_combos, crowded).mean()
    assert issue(ExtremenessPoolPredictor.QUIET_POWER) < issue(0) and issue(3) < 0.97 * everyone and set(asked) == {1255}


def test_prediction_still_works_without_a_popularity_model(predictor, monkeypatch):
    monkeypatch.setattr(popularity, "load_model", lambda cutoff: None)
    assert len(predictor.predict(num_sets=5, seed=1)) == 5


def test_shared_prize_table_matches_the_exact_chance_of_two_tickets():
    base = [1, 2, 3, 4, 5, 6]
    for shared, draws in enumerate(SHARED_PRIZE_DRAWS[:6]):
        pair = [base, base[:shared] + list(range(40, 46 - shared))]
        assert 2 * 194130 - portfolio_probability(pair)["winning_draw_count"] == draws


def test_least_shared_tickets_do_not_overlap_when_they_can_avoid_it():
    pool = np.array([range(first, first + 6) for first in range(1, 41)])
    seen = set()
    for seed in range(30):
        chosen = least_shared(pool, 4, np.random.default_rng(seed))
        assert len(set(chosen)) == 4
        seen.add(chosen[0])
        if chosen[0] % 6 == 0:  # 1, 7, 13처럼 나누어떨어지는 자리에서 시작하면 끝까지 안 겹치게 고를 수 있다.
            assert len(np.unique(pool[chosen[:2]])) == 12
    assert len(seen) > 10 and len(least_shared(pool[:3], 5, np.random.default_rng(0))) == 3
    held = [list(range(1, 7)), list(range(7, 13))]  # 가진 표가 있으면 첫 장부터 그 표를 피한다.
    assert all(pool[least_shared(pool, 4, np.random.default_rng(seed), held=held)].min() > 12 for seed in range(10))


def test_a_bundle_goes_on_from_the_tickets_already_picked(predictor, monkeypatch):
    """앞에 고른 표를 알려 주면 다시 내지 않고, 합친 묶음이 따로 고른 것보다 하나라도 5등 이상일 확률이 높다."""
    monkeypatch.setattr(popularity, "load_model", lambda cutoff: numbers_model(**{f"n{n}": 0.002 * n for n in range(1, 46)}))
    numbers = lambda tickets: [t["numbers"] for t in tickets]
    chance = lambda tickets: portfolio_probability(tickets)["probability"]

    def twice(together, seed):
        held = []
        for turn in range(2):
            held += numbers(predictor.bundle(5, seed=100 * seed + turn, held=held if together else ()))
        return held

    joined, apart = ([twice(together, seed) for seed in range(3)] for together in (True, False))
    assert all(len(set(map(tuple, tickets))) == 10 for tickets in joined)
    assert min(map(chance, joined)) > max(map(chance, apart)) and min(map(chance, joined)) > chance(numbers(predictor.bundle(10, seed=1))) - 0.005
    assert predictor.bundle(5, seed=1, held=joined[0]) == predictor.bundle(5, seed=1, held=joined[0])
    # 정한 번호가 든 조합을 다 내고 나면 앞에 낸 표를 되풀이하지 않고 빈 목록을 준다.
    having = [row for row in predictor._pool_combos.tolist() if {3, 17} <= set(row)]
    assert predictor.bundle(5, include=[3, 17], held=having[:-4]) == []
    left = predictor.bundle(5, include=[3, 17], held=[row[::-1] for row in having[:-5]])  # 번호의 차례가 달라도 같은 표다.
    assert sorted(numbers(left)) == sorted(having[-5:])


def test_a_bundle_prefers_likely_tickets_while_a_flaw_is_likely(predictor, monkeypatch):
    """흠이 있는 쪽이 더 그럴듯하면 가장 많이 나올 조합에서 고른다. 적어 주는 몰림과 넣기로 한 번호는 그대로다."""
    model = numbers_model(**{f"n{n}": 0.002 * n for n in range(1, 46)})
    monkeypatch.setattr(popularity, "load_model", lambda cutoff: model)
    monkeypatch.setattr("src.core.ball_bias.KEEP", 200)
    red = np.isin(np.arange(46), range(21, 31))
    count = lambda tickets: np.mean([red[t["numbers"]].sum() for t in tickets])

    def draw(tilt, include=()):
        predictor._lean, predictor._tilt, predictor._bundle_pool = np.where(red, 0.25, -0.07)[1:], tilt, None
        return [ticket for seed in range(8) for ticket in predictor.bundle(5, include, seed=seed)]

    quiet, ringing = draw(0.4), draw(1.0)
    assert count(ringing) > count(quiet) + 1
    for ticket in ringing:
        assert ticket["crowding"] == pytest.approx(popularity.crowding([ticket["numbers"]], model)[0], abs=0.001)
    picked = draw(1.0, {7})  # 번호를 정해 조합이 몇백 개뿐이어도 기울인다.
    assert all(7 in ticket["numbers"] for ticket in picked) and count(picked) > count(draw(0.4, {7})) + 0.3


def test_a_bundle_uses_typical_candidates_that_people_buy_least(predictor, monkeypatch):
    crowded = numbers_model(**{f"n{n}": 0.01 * n for n in range(1, 46)})
    monkeypatch.setattr(popularity, "load_model", lambda cutoff: crowded)
    monkeypatch.setattr(ExtremenessPoolPredictor, "BUNDLE_SHARE", 0.3)
    quality = {tuple(row): value for row, value in zip(predictor._pool_combos.tolist(), predictor._pool_quality)}
    typical = predictor._pool_quality >= np.median(predictor._pool_quality)
    limit = np.quantile(popularity.crowding(predictor._pool_combos[typical], crowded), 0.31)
    bundles = [predictor.bundle(5) for _ in range(5)]
    for bundle in bundles:
        assert len({tuple(t["numbers"]) for t in bundle}) == 5
        for ticket in bundle:
            assert quality[tuple(ticket["numbers"])] >= np.median(predictor._pool_quality)
            assert ticket["crowding"] == pytest.approx(popularity.crowding([ticket["numbers"]], crowded)[0], abs=0.001)
            assert ticket["crowding"] <= limit + 0.001 and 0.725 <= ticket["confidence"] <= 0.95
    assert len({str(bundle) for bundle in bundles}) > 1
    assert predictor.bundle(5, seed=1) == predictor.bundle(5, seed=1)
    assert all(3 in ticket["numbers"] for ticket in predictor.bundle(5, include=[3]))
    assert predictor.bundle(5, include=[1, 2, 3, 4, 5, 6]) == []
    # 정한 번호가 든 조합이 전형성 아래 절반에만 있어도 찾아 준다.
    low = np.flatnonzero(~typical & (predictor._pool_combos == 7).any(axis=1) & (predictor._pool_combos == 11).any(axis=1))[:6]
    kept = np.r_[np.flatnonzero(~((predictor._pool_combos == 7).any(axis=1) & (predictor._pool_combos == 11).any(axis=1))), low]
    whole = predictor._pool_combos, predictor._pool_quality
    predictor._pool_combos, predictor._pool_quality = whole[0][kept], whole[1][kept]
    asked = predictor.bundle(5, include=[7, 11])
    assert len(low) == 6 and len(asked) == 5 and {tuple(t["numbers"]) for t in asked} <= set(map(tuple, whole[0][low].tolist()))
    predictor._pool_combos, predictor._pool_quality = whole
    # 번호를 정해 넣어 조합이 적어도 누를 때마다 다른 묶음이 나온다.
    few = {frozenset(tuple(t["numbers"]) for t in predictor.bundle(5, include=[3, 17], seed=seed)) for seed in range(20)}
    assert len(few) > 8
    # 후보를 다시 만들면 옛 후보에서 고르지 않는다.
    predictor._pool_combos, predictor._pool_quality = predictor._pool_combos[:300], predictor._pool_quality[:300]
    assert {tuple(t["numbers"]) for t in predictor.bundle(5)} <= set(map(tuple, predictor._pool_combos.tolist()))
    predictor._bundle_pool = None
    monkeypatch.setattr(popularity, "load_model", lambda cutoff: None)
    with pytest.raises(RuntimeError, match="몰림 모형이 없어"):
        predictor.bundle(5)
