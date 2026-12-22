"""역대 0회 모습 제거와, 발행분끼리 같은 추첨에 몰리지 않게 고르는 순위의 시험."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.diversity_selector import DiversitySelector, shared_win_cost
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
    others = [[1, 7, 8, 9, 10, 11], [1, 2, 7, 8, 9, 10], [1, 2, 3, 7, 8, 9], [1, 2, 3, 4, 7, 8]]
    member = np.zeros(46, dtype=np.int8)
    member[base] = 1
    base_wins = member[draws].sum(axis=1) >= 4
    for other in others:
        member = np.zeros(46, dtype=np.int8)
        member[other] = 1
        assert shared_win_cost(np.array([other]), [base])[0] == (base_wins & (member[draws].sum(axis=1) >= 4)).sum()
    assert shared_win_cost(np.array(others), [base, base]).tolist() == [
        2 * v for v in shared_win_cost(np.array(others), [base]).tolist()]
    assert shared_win_cost(np.array(others), []).tolist() == [0, 0, 0, 0]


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
    monkeypatch.setattr(ExtremenessPoolPredictor, "SPREAD_CANDIDATES", 6000)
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


@pytest.mark.parametrize("issued,expected", [(None, None), ([[1, 2, 3, 4, 5, 6]], 6000)])
def test_only_issued_tickets_narrow_the_candidates(predictor, monkeypatch, issued, expected):
    seen = []
    original = DiversitySelector.select_prize_portfolio

    def spy(self, pool, **kwargs):
        seen.append(len(pool))
        return original(self, pool, **kwargs)

    monkeypatch.setattr(DiversitySelector, "select_prize_portfolio", spy)
    assert len(predictor.predict(prior_tickets=issued)) == 5
    assert seen == [expected or len(predictor._pool_combos)]


def test_curve_does_not_count_a_winner_the_real_pool_would_have_skipped(monkeypatch):
    from src.core import extremeness_threshold_selector as selector

    rows = [(i + 1, ticket.tolist()) for i, ticket in enumerate(random_tickets(400, 1))]
    rows += [(401, [3, 11, 18, 26, 32, 41]), (402, [1, 2, 3, 4, 5, 6])]
    combos = random_tickets(1000, 4)
    monkeypatch.setattr(selector, "_load_winning_rows", lambda db: rows)
    monkeypatch.setattr(selector, "_load_curve_weights", lambda **kwargs: (None, "unweighted"))
    monkeypatch.setattr(selector, "_make_curve_scorer",
                        lambda *args: SimpleNamespace(score=lambda c: np.zeros(len(c), dtype=np.float32)))
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", classmethod(lambda cls: combos))
    row = selector.evaluate_threshold_curve(None, grid=[500], folds=1, window=2, include_report_only=False)["curve"][0]
    assert row["observed_hits"] == 1
