"""Rust 로 옮긴 계산(src/native)이 numpy 코드와 비트까지 같은 답을 내는지 본다."""
from itertools import combinations
import os
import subprocess
import sys

import numpy as np
import pytest

from src.core import fast, popularity, rare_patterns as rare, stage_rules
from src.core.extremeness_scorer import ExtremenessScorer
from src.core.stage_rules import STATIC, shape_values

pytestmark = pytest.mark.unit
native = pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="미리 지은 파일은 윈도우와 리눅스용만 있다")


def random_tickets(count, seed):
    return (np.sort(np.random.default_rng(seed).random((count, 45)).argsort(axis=1)[:, :6], axis=1) + 1).astype(np.int8)


@native
def test_the_shipped_file_works_on_this_computer():
    assert fast.native is not None and fast.native.__version__ == fast.VERSION
    assert tuple(fast.native.PATTERNS) == tuple(STATIC)


@native
def test_every_pattern_value_matches_the_slow_definition():
    edges = [[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45], [1, 2, 4, 8, 16, 32], [1, 3, 9, 27, 30, 45], [5, 10, 15, 20, 25, 30],
             [1, 9, 17, 25, 33, 41], [12, 13, 21, 31, 34, 43], [1, 2, 3, 43, 44, 45], [16, 24, 36, 38, 40, 45]]
    small = list(combinations(range(1, 13), 6))  # 작은 번호끼리는 곱과 간격의 모습이 많이 나온다
    tickets = np.vstack([edges, small, random_tickets(40_000, 1)]).astype(np.int8)
    found, slow = fast.native.pattern_values(tickets), shape_values(tickets)
    wrong = [name for i, name in enumerate(STATIC) if not np.array_equal(found[:, i], slow[name])]
    assert wrong == [] and found.shape == (len(tickets), 95)
    assert np.array_equal(fast.native.pattern_values(tickets[:, ::-1]), found)  # 번호의 차례는 상관없다


def drawn_lines(kind):
    """앞 번호만 보고 건너뛰는 규칙이 틀리면 드러나게, 실제와 비슷한 선과 일부러 뒤죽박죽으로 만든 표를 쓴다."""
    seven = np.random.default_rng(2).random((1200, 45)).argsort(axis=1)[:, :7] + 1
    lines = rare.Lines(seven[:, :6], seven[:, 6], rare.NEVER if kind == "실제와 비슷함" else 10)
    if kind == "뒤죽박죽":
        g = np.random.default_rng(3)
        for name, common in lines.table.items():
            removed = common == 0
            common[g.random(len(common)) < 0.01] = 0
            revived = removed & (g.random(len(common)) < 0.6)  # 많을수록 드물다는 차례가 깨진다
            common[revived] = g.random(int(revived.sum())) + 0.01
    return lines


@native
@pytest.mark.parametrize("kind", ["실제와 비슷함", "세게 그음", "뒤죽박죽"])
def test_the_same_tickets_are_kept_out_of_all_eight_million(kind, monkeypatch):
    lines = drawn_lines(kind)
    pool, least = rare.common(lines)
    monkeypatch.setattr(rare.fast, "native", None)
    slow, share = rare.common(lines)
    assert 10_000 < len(pool) < 8_100_000 and pool.dtype == np.int8
    assert np.array_equal(pool, slow) and np.array_equal(least, share)


@native
def test_everything_is_kept_when_there_is_no_line():
    lines = drawn_lines("실제와 비슷함")
    lines.table = {name: np.ones_like(common) for name, common in lines.table.items()}
    pool, least = rare.common(lines)
    assert np.array_equal(pool, ExtremenessScorer.all_combinations()) and least.min() == least.max() == 1


@native
def test_overlaps_with_past_winners_are_counted_the_same(monkeypatch):
    draws = random_tickets(260, 8)
    draws[40], draws[90] = draws[3], draws[3]  # 같은 조합이 다시 나와도 센다
    found = stage_rules.near_history(draws)
    monkeypatch.setattr(stage_rules.fast, "native", None)
    slow = stage_rules.near_history(draws)
    assert all(np.array_equal(a, b) for a, b in zip(found, slow)) and found[0].shape == (260, 4) and found[1].shape == (261, 4, 7)
    assert found[0][40].tolist() == [6, 6, 6, 6] and found[0][90].tolist() == [6, 6, 6, 6] and np.allclose(found[1].sum(2), 1)


@native
def test_crowding_matches_to_the_last_bit(monkeypatch):
    g, tickets = np.random.default_rng(4), random_tickets(30_000, 5)
    model = {"constant": 0.973, "coefficients": g.normal(0, 0.05, popularity.WIDTH).round(6).tolist()}
    found = popularity.crowding(tickets, model)
    assert np.array_equal(popularity.crowding(tickets[:, ::-1], model), found)
    monkeypatch.setattr(popularity.fast, "native", None)
    assert np.array_equal(popularity.crowding(tickets, model), found) and found.dtype == np.float32


@native
def test_crowding_is_learned_from_the_same_counts(monkeypatch):
    numbers = random_tickets(6, 6)
    bonus = np.array([next(n for n in range(45, 0, -1) if n not in row) for row in numbers])
    rows = {"numbers": numbers, "bonus": bonus}
    found = popularity.measure(rows)
    monkeypatch.setattr(popularity.fast, "native", None)
    assert all(np.array_equal(a, b) for a, b in zip(found, popularity.measure(rows)))


@native
def test_wrong_tickets_and_tables_are_refused():
    good, table, counts = random_tickets(3, 7), np.ones((95, 1700), np.float32), np.ones((1, 7), np.float32)
    for bad in ([[1, 2, 3, 4, 5, 5]], [[0, 1, 2, 3, 4, 5]], [[1, 2, 3, 4, 5, 46]], [[-1, 2, 3, 4, 5, 6]]):
        with pytest.raises(ValueError):
            fast.native.pattern_values(np.array(bad, np.int8))
    with pytest.raises(ValueError):
        fast.native.pattern_values(good[:, :5])
    with pytest.raises(ValueError):
        fast.native.keep_common(table[:, :9], [2], counts, good, [0], counts, 1)
    with pytest.raises(ValueError):
        fast.native.keep_common(table, [2, 4], counts, good, [0], counts, 1)
    with pytest.raises(ValueError):
        fast.native.near_history(good, [300], 1)  # 255회까지만 셀 수 있다
    with pytest.raises(ValueError):
        fast.native.tier_counts(good, [int(good[0, 0]), 45, 45], 1)
    with pytest.raises(TypeError):
        fast.native.pattern_values(good.astype(np.int64))


def test_numpy_is_used_when_the_file_is_switched_off():
    code = "from src.core import fast; print(fast.native)"
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "LOTTO_NATIVE": "0"},
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "None"
