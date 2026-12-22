"""역대 0회 모습 제거와, 발행분끼리 같은 추첨에 몰리지 않게 고르는 순위의 시험."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.diversity_selector import DiversitySelector, fill_disjoint, shared_win_cost
from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor
from src.core.extremeness_scorer import ExtremenessScorer
from src.core.occurrence_patterns import never_seen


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


def test_shared_win_cost_counts_draws_where_both_tickets_match_four():
    draws = ExtremenessScorer.all_combinations()
    base = [1, 2, 3, 4, 5, 6]
    others = [[1, 7, 8, 9, 10, 11], [1, 2, 7, 8, 9, 10], [1, 2, 3, 7, 8, 9], [1, 2, 3, 4, 7, 8],
              [1, 2, 3, 4, 5, 7]]
    member = np.zeros(46, dtype=np.int8)
    member[base] = 1
    base_wins = member[draws].sum(axis=1) >= 4
    for other in others:
        member = np.zeros(46, dtype=np.int8)
        member[other] = 1
        assert shared_win_cost(np.array([other]), [base])[0] == (base_wins & (member[draws].sum(axis=1) >= 4)).sum()
    assert shared_win_cost(np.array(others), [base, base]).tolist() == [
        2 * v for v in shared_win_cost(np.array(others), [base]).tolist()]
    assert shared_win_cost(np.array(others), []).tolist() == [0] * 5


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
    monkeypatch.setattr(ExtremenessPoolPredictor, "SPREAD_CANDIDATES", 600)
    monkeypatch.setattr("src.core.popularity.load_model", lambda cutoff: None)  # 몰림으로 좁히기는 따로 시험한다.
    result = ExtremenessPoolPredictor(SimpleNamespace(get_all_numbers=lambda: []), target_K=20000)
    result._pool_combos = np.unique(random_tickets(20000, 3), axis=0).astype(np.int8)
    result._pool_quality = np.zeros(len(result._pool_combos), dtype=np.float32)
    return result


def test_issued_tickets_steer_the_next_batch_to_uncovered_draws(predictor, monkeypatch):
    issued = predictor._pool_combos[:600].tolist()
    chosen = np.array([p["numbers"] for p in predictor.predict(prior_tickets=issued, seed=1)])
    assert len(np.unique(chosen)) == 30 and not {tuple(t) for t in chosen} & {tuple(t) for t in issued}
    monkeypatch.setenv("LOTTO_GLOBAL_COVER", "0")
    ignored = np.array([p["numbers"] for p in predictor.predict(prior_tickets=issued, seed=1)])
    limit = np.quantile(shared_win_cost(predictor._pool_combos, issued), 0.3)
    assert shared_win_cost(chosen, issued).max() <= limit < shared_win_cost(ignored, issued).mean()


@pytest.mark.parametrize("count", [0, 600])
def test_every_seed_draws_another_part_of_the_pool(predictor, count):
    """발행이 쌓여도 seed 가 다르면 다른 번호가 나온다. 기록이 따로인 화면 서버와 매시 작업이 같은 번호를 내지 않게 한다."""
    issued = predictor._pool_combos[:count].tolist()
    draw = lambda seed: [tuple(p["numbers"]) for p in predictor.predict(prior_tickets=issued, seed=seed)]
    batches = [draw(seed) for seed in range(6)]
    assert all(len({n for t in batch for n in t}) == 30 for batch in batches)
    assert len({t for batch in batches for t in batch}) >= 25 and draw(3) == batches[3]


def test_batch_stays_disjoint_when_the_nearest_candidates_share_a_number(predictor, monkeypatch):
    """덜 겹치는 후보가 적게 나간 번호 하나에 쏠려도, 모자란 장을 후보 전체에서 채워 5장이 서로 안 겹친다."""
    monkeypatch.setattr(ExtremenessPoolPredictor, "SPREAD_CANDIDATES", 60)
    issued = [t for t in random_tickets(4000, 5).tolist() if 45 not in t]
    nearest = np.argsort(shared_win_cost(predictor._pool_combos, issued), kind="stable")[:60]
    assert (predictor._pool_combos[nearest] == 45).any(axis=1).all()
    batch = predictor.predict(prior_tickets=issued, seed=1)
    chosen = np.array([p["numbers"] for p in batch])
    assert chosen.shape == (5, 6) and len(np.unique(chosen)) == 30
    assert not {tuple(t) for t in chosen} & {tuple(t) for t in issued}
    assert batch[0]["portfolio_probability"]["improvement_vs_previous"] > 0


def test_filling_takes_the_best_free_ticket_that_is_not_issued():
    pool = np.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18], [1, 19, 20, 21, 22, 23]])
    first, best, other = tuple(range(1, 7)), tuple(range(7, 13)), tuple(range(13, 19))
    quality, cost = np.array([0, 5, 1, 9]), np.zeros(4)
    assert fill_disjoint([first, (6, 7, 8, 9, 10, 11)], 2, pool, quality, cost) == [first, best]
    assert fill_disjoint([first], 2, pool, quality, cost, excluded={best}) == [first, other]
    assert fill_disjoint([first], 5, pool, quality, cost) == [first, best, other]  # 더 없으면 모자란 채로 둔다.
    issued = [(7, 8, 9, 10, 11, n) for n in range(19, 46)] * 4  # 가장 덜 겹치는 100개가 모두 이미 나갔어도 그다음을 찾는다.
    many = np.array([*issued, other])
    assert fill_disjoint([first], 2, many, np.zeros(109), np.arange(109), excluded=set(issued)) == [first, other]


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
    predictor = ExtremenessPoolPredictor(SimpleNamespace(get_all_numbers=lambda: rows), target_K=50,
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
