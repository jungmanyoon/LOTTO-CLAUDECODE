"""빠르게 고친 채점과 패턴 계산이 고치기 전의 식과 끝자리까지 같은지 본다."""
import importlib.util
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import extremeness_scorer, historical_filter_features
from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor
from src.core.extremeness_scorer import CHUNK, ExtremenessScorer, Tickets
from src.core.occurrence_patterns import CATEGORICAL, never_seen, static_values

_spec = importlib.util.spec_from_file_location(
    "pool_scoring_reference", Path(__file__).resolve().parent / "fixtures/pool_scoring_reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


def random_tickets(count, seed):
    picked = np.random.default_rng(seed).random((count, 45)).argsort(axis=1)[:, :6] + 1
    return np.sort(picked, axis=1).astype(np.int16)


# 무작위 표본에는 드문 모습(긴 연속, 등차, 등비)을 따로 더한다. 묶음 경계를 넘도록 CHUNK 보다 많이 쓴다.
TICKETS = np.vstack([
    random_tickets(CHUNK + 900, 1),
    [np.arange(start, start + 6 * step, step) for step in range(1, 9) for start in range(1, 46 - 5 * step)],
    [[1, 2, 4, 8, 16, 32], [1, 3, 9, 27, 36, 45], [5, 15, 25, 35, 40, 45], [1, 11, 21, 31, 41, 45],
     [1, 2, 3, 43, 44, 45]],
]).astype(np.int16)
WINNERS = random_tickets(700, 2)


def same_bits(left, right):
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


@pytest.fixture(params=["균등", "가중"])
def scorer(request):
    weights = {"max_consecutive": 1.7, "odd_count": 0.3, "max_same_last_digit": 0, "max_section_occupancy": 2.9}
    scorer = ExtremenessScorer(None, alpha=0.7, penalty_weights=weights if request.param == "가중" else None)
    scorer.fit(WINNERS)
    if request.param == "가중":
        scale = np.diag(np.linspace(0.4, 2.1, 9)).astype(np.float32)
        scorer.cov_inv = (scale @ scorer.cov_inv @ scale).astype(np.float32)
    return scorer


def test_fit_learns_the_same_distribution(scorer):
    features = reference.continuous_features(WINNERS)
    assert same_bits(scorer._continuous_features(WINNERS), features)
    assert same_bits(scorer.mu, features.mean(axis=0))


@pytest.mark.parametrize("count", [1, 2, 7, len(TICKETS)])
def test_scores_match_the_old_formula_to_the_last_bit(scorer, count):
    tickets = TICKETS[-count:]
    distance, penalties, total = reference.score_components(scorer, tickets)
    found = scorer.score_components(tickets)
    assert same_bits(found["mahalanobis2"], distance) and same_bits(found["total"], total)
    for dim, values in reference.discrete_values(tickets).items():
        assert same_bits(found[f"pen_{dim}"], penalties[dim])
        assert same_bits(found["features"][dim], values.astype(np.int16))
    assert same_bits(scorer.score(tickets), total)
    # 자료형, 줄 수, 번호 순서가 달라도 같다.
    assert same_bits(scorer.score(tickets[:, ::-1].astype(np.int8), chunk_size=1000), total)
    assert same_bits(scorer.score([",".join(map(str, ticket)) for ticket in tickets]), total)


def test_scoring_rejects_impossible_tickets(scorer):
    for ticket in ([1, 2, 3, 4, 5, 46], [0, 1, 2, 3, 4, 5], [1, 1, 2, 3, 4, 5]):
        with pytest.raises(ValueError):
            scorer.score(np.array([ticket]))
    assert len(scorer.score(np.empty((0, 6), dtype=np.int8))) == 0


def test_static_patterns_match_the_old_formulas():
    expected = reference.static_values(TICKETS)
    found = static_values(TICKETS)
    assert set(found) == set(expected)
    for name, values in expected.items():
        np.testing.assert_array_equal(found[name], values, err_msg=name)
    assert list(static_values(TICKETS[:5], ["edge_sum", "sum"])) == ["edge_sum", "sum"]


def test_rounded_deviation_is_exact_for_every_possible_ticket():
    """표준편차는 번호를 똑같이 밀어도 그대로이므로 1로 시작하는 조합이 나올 수 있는 값을 모두 담는다."""
    everything = ExtremenessScorer.all_combinations()
    tickets = everything[everything[:, 0] == 1].astype(np.int16)
    np.testing.assert_array_equal(static_values(tickets, ["std_x10"])["std_x10"], np.rint(10 * tickets.std(axis=1)))


@pytest.mark.parametrize("size", [3, 60, 700])
def test_never_seen_matches_the_old_rule(size):
    history = WINNERS[:size]
    tickets = np.vstack([TICKETS, history])
    expected = reference.never_seen(tickets, history, CATEGORICAL)
    np.testing.assert_array_equal(never_seen(tickets, history), expected)
    np.testing.assert_array_equal(never_seen(tickets, history, static_values(tickets)), expected)
    assert expected[-size:].all() and expected.all() == (size == 3)  # 세 회차뿐이면 모든 조합이 처음 보는 모습이다.


def test_all_combinations_are_every_ticket_in_order():
    combos = ExtremenessScorer.all_combinations()
    assert combos.shape == (8_145_060, 6) and combos.dtype == np.int8 and not combos.flags.writeable
    assert combos[:1000].tolist() == [list(ticket) for _, ticket in zip(range(1000), combinations(range(1, 46), 6))]
    # 번호가 오름차순이고 앞 조합보다 늘 크며 수가 C(45,6) 이면 빠지거나 겹친 조합이 없다.
    assert all((combos[:, i] < combos[:, i + 1]).all() for i in range(5)) and combos.min() == 1 and combos.max() == 45
    code = combos[:, 0].astype(np.int64)
    for column in combos.T[1:]:
        code = code * 46 + column
    assert (code[1:] > code[:-1]).all()


def test_counting_bits_without_numpy_2(scorer, monkeypatch):
    bits = Tickets(TICKETS).bits
    expected = scorer.score(TICKETS)
    assert extremeness_scorer._count_bits_by_table(bits).tolist() == [6] * len(TICKETS)
    table = bits[:60].reshape(20, 3) & bits[:20, None]  # 여러 회차를 한꺼번에 셀 때는 2차원이다.
    counted = extremeness_scorer._count_bits_by_table(table)
    assert counted.shape == (20, 3) and counted.tolist() == [[bin(word).count("1") for word in row] for row in table.tolist()]
    assert extremeness_scorer._count_bits_by_table(table.T).tolist() == counted.T.tolist()
    monkeypatch.setattr(extremeness_scorer, "count_bits", extremeness_scorer._count_bits_by_table)
    assert same_bits(scorer.score(TICKETS), expected)


def test_diagnostics_and_screen_table_match_the_old_counts(scorer, monkeypatch):
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", classmethod(lambda cls: TICKETS))
    found = scorer.score_components(TICKETS)
    pool_index = ExtremenessScorer.select_pool(found["total"], 900)
    predictor = ExtremenessPoolPredictor(SimpleNamespace(get_all_numbers=lambda: []), target_K=900)
    predictor._pool_combos = TICKETS[pool_index]
    diagnostics = predictor._build_pool_diagnostics(found, found["total"], pool_index, True, 700)
    expected = reference.pool_diagnostics(found, found["total"], TICKETS, pool_index)
    assert list(diagnostics["contrib"].values()) == [round(value, 1) for value in expected["contrib"]]
    assert list(diagnostics["intuitive"].values()) == [round(value, 1) for value in expected["intuitive"]]
    assert [e["numbers"] for e in diagnostics["examples"]] == TICKETS[expected["extremes"]].tolist()
    assert diagnostics["pool_sum_mean"] == round(expected["pool_sum_mean"], 1)
    assert diagnostics["pool_odd_mean"] == round(expected["pool_odd_mean"], 1)
    table = predictor._pattern_table(TICKETS, found["features"], pool_index, WINNERS)
    assert [[[row["wins"], row["total"], row["kept"]] for row in part["rows"]] for part in table] == \
        reference.pattern_counts(TICKETS, found["features"], pool_index, WINNERS)


def test_static_formulas_cover_every_registered_feature():
    assert set(historical_filter_features.STATIC_FORMULAS) | historical_filter_features.DYNAMIC_FEATURES == \
        set(historical_filter_features.FEATURE_NAMES)
