"""역대 0회 모습 제거와, 이미 낸 표가 덮지 못한 추첨을 새로 덮는 표 고르기의 시험."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import diversity_selector
from src.core.diversity_selector import widest
from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor
from src.core.extremeness_scorer import ExtremenessScorer
from src.core.occurrence_patterns import never_seen
from src.core.stage_rules import neighbours


def random_tickets(count, seed):
    return np.sort(np.random.default_rng(seed).random((count, 45)).argsort(axis=1)[:, :6] + 1, axis=1)


def test_never_seen_covers_new_counts_new_extremes_and_repeated_winners():
    history = np.vstack([random_tickets(400, 1), [[2, 9, 17, 25, 33, 40]]])
    checked = [[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45], [2, 9, 17, 25, 33, 40], [3, 11, 18, 26, 32, 41]]
    assert never_seen(checked, history).tolist() == [True, True, True, False]
    # 이력에 있던 모습은 그 회차 자신을 뺀 뒤에도 규칙이 같다(순서와 무관).
    assert never_seen([[40, 33, 25, 17, 9, 2]], history).tolist() == [True]
    with pytest.raises(ValueError, match="history"):
        never_seen(checked, [])


def fresh_draws(ticket, issued):
    """ticket 이 4개 이상 맞는 추첨 가운데 issued 의 어느 표도 4개 이상 맞지 않는 것의 수. 814만 추첨을 모두 본다."""
    draws = ExtremenessScorer.all_combinations()
    wins = lambda numbers: np.isin(np.arange(46), numbers).astype(np.int8)[draws].sum(axis=1) >= 4
    open_draws = wins(ticket)
    for other in issued:
        open_draws &= ~wins(other)
    return int(open_draws.sum())


@pytest.fixture(params=["native", "numpy"])
def engine(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(diversity_selector.fast, "native", None)
    elif diversity_selector.fast.native is None:
        pytest.skip("이 컴퓨터에 맞는 빠른 파일이 없다")


def test_the_ticket_that_covers_the_most_new_draws_is_chosen(engine):
    issued = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [1, 2, 3, 7, 8, 9], [10, 20, 30, 40, 41, 45]]
    rows = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [1, 2, 3, 4, 7, 8], [1, 2, 3, 10, 20, 30], [1, 2, 10, 20, 30, 40], [1, 7, 13, 20, 30, 40]]
    fresh = [fresh_draws(row, issued) for row in rows]
    assert fresh[0] == 0 and max(fresh) < 11_350  # 한 장은 번호가 4개 이상 같은 추첨 11,350개를 덮는다.
    flat, free, cost = np.zeros(6), [[11, 12, 13, 14, 15, 16]], np.ones(6)
    for left in range(6, 1, -1):  # 고른 것을 아주 비싸게 매겨 빼 가면 새로 덮는 수가 많은 차례로 나온다.
        found = widest(rows, cost, flat, issued, 1, 1)[0]
        assert cost[found] == 1 and fresh[found] == sorted(fresh)[left - 1]
        cost[found] = 1e9
    # 몰림으로 나눈 값이 큰 것을 고른다.
    cost = np.array(fresh) / 1000 + 0.001
    cost[2] *= 0.9
    assert widest(rows, cost, flat, issued, 1, 1) == [2]
    assert widest(free + rows, np.ones(7), np.zeros(7), [], 1, 1) == [0]


def test_among_the_widest_tickets_the_preferred_one_wins(engine):
    rows, like = random_tickets(3000, 11), np.random.default_rng(12).random(3000)
    issued = random_tickets(300, 13)
    first = widest(rows, np.ones(3000), np.zeros(3000), issued, 1, 1)
    assert widest(rows, np.ones(3000), like, issued, 1, 3000) == [int(like.argmax())]
    best = widest(rows, np.ones(3000), like, issued, 1, 25)[0]
    values = [fresh_draws(rows[i], []) for i in (best, first[0])]
    assert values == [11_350, 11_350] and like[best] > np.median(like)


def test_a_batch_shares_no_number_until_it_has_to(engine):
    rows = random_tickets(4000, 14)
    chosen = widest(rows, np.ones(4000), np.zeros(4000), random_tickets(200, 15), 5, 10)
    assert len(np.unique(rows[chosen])) == 30
    few = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [7, 8, 9, 10, 11, 12]]
    picked = widest(few, np.ones(3), np.arange(3.0), [], 5, 3)
    assert picked[:2] in ([2, 0], [2, 1]) and sorted(picked) == [0, 1, 2]  # 안 겹치는 것이 없으면 겹치는 것도 낸다.
    assert widest(np.zeros((0, 6)), [], [], [], 5, 3) == []


@pytest.mark.parametrize("count", [0, 40, 1500])
def test_rust_and_numpy_choose_the_same_tickets(count, monkeypatch):
    if diversity_selector.fast.native is None:
        pytest.skip("이 컴퓨터에 맞는 빠른 파일이 없다")
    generator = np.random.default_rng(count)
    rows, issued = random_tickets(20_000, 16), random_tickets(count, 17)
    cost, like = generator.random(20_000) + 0.7, generator.random(20_000)
    loose = widest(rows, cost, like, issued, 8, 10, apart=False)
    quick = widest(rows, cost, like, issued, 8, 10)
    monkeypatch.setattr(diversity_selector.fast, "native", None)
    assert widest(rows, cost, like, issued, 8, 10) == quick and len(set(quick)) == 8
    assert widest(rows, cost, like, issued, 8, 10, apart=False) == loose and len(set(loose)) == 8 and loose[0] == quick[0]


def test_pool_skips_never_seen_tickets_and_refills_to_the_requested_size():
    history = random_tickets(400, 1)
    combos = random_tickets(6000, 2)
    scores = np.arange(6000, dtype=np.float32)
    blocked = never_seen(combos, history)
    predictor = ExtremenessPoolPredictor(None, target_K=2000)
    index, removed = predictor._select_seen_pool(scores, combos, history)
    assert len(index) == 2000 and not blocked[index].any()
    assert sorted(index) == np.flatnonzero(~blocked)[:2000].tolist()
    assert removed == blocked[:2000].sum() > 0
    # 허용되는 조합이 요청보다 적으면 있는 만큼만 남긴다.
    predictor.target_K = 6000
    assert len(predictor._select_seen_pool(scores, combos, history)[0]) == (~blocked).sum()


@pytest.fixture
def predictor(monkeypatch):
    monkeypatch.delenv("LOTTO_GLOBAL_COVER", raising=False)
    monkeypatch.setattr("src.core.popularity.load_model", lambda cutoff: None)  # 몰림은 따로 시험한다.
    result = ExtremenessPoolPredictor(SimpleNamespace(get_all_numbers=lambda: []), target_K=20000)
    result._pool_combos = np.unique(random_tickets(40000, 3), axis=0).astype(np.int8)
    result._pool_quality = np.random.default_rng(4).random(len(result._pool_combos)).astype(np.float32)
    return result


def test_issued_tickets_steer_the_next_batch_to_uncovered_draws(predictor, monkeypatch):
    issued = predictor._pool_combos[::60].tolist()
    draw = lambda: [tuple(p["numbers"]) for p in predictor.predict(prior_tickets=issued, seed=1)]
    chosen = draw()
    assert len({n for t in chosen for n in t}) == 30 and not set(chosen) & {tuple(t) for t in issued}
    monkeypatch.setenv("LOTTO_GLOBAL_COVER", "0")
    ignored = draw()
    assert not set(ignored) & {tuple(t) for t in issued}  # 끄더라도 이미 낸 표를 다시 내지는 않는다.
    covered = np.unique(np.concatenate([np.concatenate(neighbours(t)) for t in issued]))
    fresh = [np.mean([(~np.isin(np.concatenate(neighbours(t)), covered)).sum() for t in batch]) for batch in (chosen, ignored)]
    assert fresh[0] > 1.05 * fresh[1]


@pytest.mark.parametrize("count", [0, 600])
def test_every_seed_draws_another_part_of_the_pool(predictor, count, monkeypatch):
    """발행이 쌓여도 seed 가 다르면 다른 번호가 나온다. 기록이 따로인 화면 서버와 매시 작업이 같은 번호를 내지 않게 한다."""
    issued = predictor._pool_combos[:count].tolist()
    draw = lambda seed: [tuple(p["numbers"]) for p in predictor.predict(prior_tickets=issued, seed=seed)]
    batches = [draw(seed) for seed in range(6)]
    assert all(len({n for t in batch for n in t}) == 30 for batch in batches)
    assert len({t for batch in batches for t in batch}) >= 20 and draw(3) == batches[3]  # 여기서는 후보의 절반씩 뽑아 본다.
    monkeypatch.setattr(predictor, "DRAW_LEAST", 2000)  # 운영에서는 후보의 50분의 1만 뽑아 본다.
    predictor._lean, predictor._tilt = np.where(np.arange(45) < 10, 0.3, 0.0), 1.0  # 흠이 있다고 보고 고를 때도
    leaned = [draw(seed) for seed in range(6)]
    assert np.mean([number <= 10 for batch in leaned for t in batch for number in t]) > 0.4
    assert len({t for batch in leaned for t in batch}) >= 20 and draw(3) == leaned[3]


def test_a_flaw_puts_the_likely_tickets_first(predictor):
    """흠이 있을 가능성이 클수록 1등이 나올 가능성이 큰 표를 먼저 고르고, 5장끼리 번호가 겹치는 것도 허락한다."""
    issued, red = predictor._pool_combos[::60].tolist(), np.isin(np.arange(46), range(21, 31))
    draw = lambda: np.array([[p["numbers"] for p in predictor.predict(prior_tickets=issued, seed=seed)] for seed in range(5)])
    count = lambda batches: red[batches].sum(axis=2).mean()
    quiet = draw()
    assert predictor._tilt == 0 and all(len(np.unique(batch)) == 30 for batch in quiet)
    predictor._lean = np.where(red, 0.25, -0.07)[1:]
    assert np.array_equal(draw(), quiet)  # 조용하면 배운 무게가 있어도 쓰지 않는다.
    predictor._tilt = 0.1
    slight = draw()
    assert all(len(np.unique(batch)) == 30 for batch in slight)  # 가능성이 낮을 때는 5장끼리 겹치지 않게 둔다.
    predictor._tilt = 1.0
    ringing = draw()
    assert count(ringing) > count(slight) + 0.5 and count(slight) == 2 > count(quiet)  # 겹치지 않는 5장에 빨간 번호 열 개를 모두 쓴다.
    assert min(len(np.unique(batch)) for batch in ringing) < 30 and all(len({*map(tuple, batch.tolist())}) == 5 for batch in ringing)
    assert not {tuple(t) for batch in ringing.tolist() for t in batch} & {tuple(t) for t in issued}


def test_the_first_tickets_of_a_draw_are_not_stuck_to_small_numbers(predictor):
    """이미 낸 표가 없으면 새로 덮는 수가 모두 같다. 그때 번호 순으로 고르면 첫 표가 늘 1, 2, 3 으로 시작한다."""
    first = np.array([predictor.predict(seed=seed)[0]["numbers"] for seed in range(20)])
    assert first[:, 0].mean() > 3 and (first[:, 2] <= 5).mean() < 0.3 and len(np.unique(first, axis=0)) > 10


def test_tickets_close_to_rare_patterns_are_put_off(predictor):
    ranked = np.sort(predictor._pool_quality)
    quality = dict(zip(map(tuple, predictor._pool_combos.tolist()), predictor._pool_quality))
    issued = []
    for seed in range(12):
        issued += [tuple(p["numbers"]) for p in predictor.predict(prior_tickets=issued, seed=seed)]
    places = np.searchsorted(ranked, [quality[t] for t in issued]) / len(ranked)
    assert len(set(issued)) == 60 and places.mean() > 0.65 and (places < 0.2).mean() < 0.1


def test_a_large_request_is_filled_and_an_exhausted_pool_gives_what_is_left(predictor):
    assert len({tuple(p["numbers"]) for p in predictor.predict(num_sets=250, seed=1)}) == 250
    predictor._pool_combos, predictor._pool_quality = predictor._pool_combos[:8], predictor._pool_quality[:8]
    left = predictor.predict(prior_tickets=predictor._pool_combos[:6].tolist(), seed=1)
    assert sorted(tuple(p["numbers"]) for p in left) == sorted(map(tuple, predictor._pool_combos[6:].tolist()))
    assert predictor.predict(prior_tickets=predictor._pool_combos.tolist(), seed=1) == []


def curve_hits(monkeypatch, winners, combos, score, size):
    from src.core import extremeness_threshold_selector as selector

    rows = [(i + 1, ticket.tolist()) for i, ticket in enumerate(random_tickets(400, 1))]
    rows += [(401 + i, winner) for i, winner in enumerate(winners)]
    monkeypatch.setattr(selector, "_load_winning_rows", lambda db: rows)
    monkeypatch.setattr(selector, "_load_curve_weights", lambda **kwargs: (None, "unweighted"))
    monkeypatch.setattr(selector, "_make_curve_scorer",
                        lambda *args: SimpleNamespace(score=score))
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", classmethod(lambda cls: combos))
    return selector.evaluate_threshold_curve(None, grid=[size], folds=1, window=len(winners),
                                             include_report_only=False)["curve"][0]


def test_curve_counts_winners_exactly_as_the_real_pool_would(monkeypatch):
    plain, strange = [3, 11, 18, 26, 32, 41], [1, 2, 3, 4, 5, 6]
    row = curve_hits(monkeypatch, [plain, strange], random_tickets(1000, 4),
                     lambda c: np.zeros(len(c), dtype=np.float32), 500)
    assert row["observed_hits"] == 1
    # 1순위가 0회 모습이면 실제 풀은 2순위로 채운다. 곡선도 그 2순위 당첨을 세야 한다.
    row = curve_hits(monkeypatch, [plain], np.array([strange, plain]),
                     lambda c: np.asarray(c)[:, 0].astype(np.float32), 1)
    assert (row["observed_hits"], row["pool_ratio"]) == (1, 0.5)


def test_pool_cache_is_not_reused_after_the_selection_code_changes(monkeypatch, tmp_path):
    from src.core import occurrence_patterns

    rows = [(i + 1, ",".join(map(str, t)), 45) for i, t in enumerate(random_tickets(400, 1).tolist())]
    with_bonus = [(r, (*map(int, text.split(",")), bonus)) for r, text, bonus in rows]
    predictor = ExtremenessPoolPredictor(
        SimpleNamespace(get_all_numbers=lambda: rows, get_numbers_with_bonus=lambda: with_bonus), target_K=50,
        cache_dir=str(tmp_path / "cache"))
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", classmethod(lambda cls: random_tickets(3000, 5)))
    source = tmp_path / "rules.py"
    source.write_text("a = 1")
    stamp = source.stat().st_mtime
    monkeypatch.setattr(occurrence_patterns, "__file__", str(source))
    names = []
    for text in ("a = 1", "a = 1", "a = 2"):
        source.write_text(text)
        os.utime(source, (stamp, stamp))
        predictor.build_pool(train_until=400)
        names.append(max((tmp_path / "cache").glob("*.npz"), key=lambda path: path.stat().st_mtime_ns).name)
    assert names[0] == names[1] != names[2]
