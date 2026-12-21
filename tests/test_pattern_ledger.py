"""패턴 장부(값별 제외 내역 로그) 테스트."""

from itertools import combinations
import logging
import math

import numpy as np
import pytest

from src.core import pattern_ledger as ledger
from src.core.pattern_ledger import TOTAL, build_ledger, match_neighborhoods, overlap_counts, static_value_counts


def _neighbors(ticket, minimum):
    """독립 검산: 주어진 당첨조합과 minimum개 이상 겹치는 조합 집합(파이썬 집합 연산)."""
    ticket = set(ticket)
    others = [n for n in range(1, 46) if n not in ticket]
    found = set()
    for keep in range(minimum, 7):
        for kept in combinations(sorted(ticket), keep):
            for added in combinations(others, 6 - keep):
                found.add(tuple(sorted(kept + added)))
    return found


@pytest.mark.unit
@pytest.mark.parametrize("size", [6, 12, 25, 30])
def test_overlap_counts_cover_all_combinations(size):
    assert sum(overlap_counts(size).values()) == TOTAL


@pytest.mark.unit
def test_match_neighborhoods_matches_independent_set_union():
    draws = [(1, 2, 3, 4, 5, 6), (1, 2, 3, 4, 5, 7), (10, 20, 30, 40, 41, 42)]
    counts, expected = match_neighborhoods(np.asarray(draws))
    for k in (6, 5, 4):
        union = set().union(*(_neighbors(d, k) for d in draws))
        assert counts[k] == len(union)
    # 회차 j의 기대값은 j보다 앞선 회차들의 영역 비율만 더한다.
    first = len(_neighbors(draws[0], 5))
    first_two = len(_neighbors(draws[0], 5) | _neighbors(draws[1], 5))
    assert expected[5] == pytest.approx((first + first_two) / TOTAL)
    assert counts[6] == 3


def _policy_and_diagnostics(raw_zero=74_613 + 100_947):
    history = [[1, [1, 2, 3, 4, 5, 6]], [2, [7, 8, 9, 10, 11, 12]], [3, [1, 13, 20, 33, 40, 45]]]
    statistics = {
        "legacy_match_max": {
            "family": "legacy:match",
            "kind": "tail",
            "observed_draws": 2,
            "counts": [{"value": 0, "count": 1}, {"value": 1, "count": 1}],
        },
        "legacy_odd_count": {
            "family": "legacy:odd_even",
            "kind": "categorical",
            "observed_draws": 3,
            "counts": [{"value": 3, "count": 3}],
        },
        "legacy_sum": {
            "family": "legacy:sum_range",
            "kind": "tail",
            "observed_draws": 3,
            "counts": [{"value": 21, "count": 1}, {"value": 57, "count": 1}, {"value": 152, "count": 1}],
        },
        "previous_overlap": {
            "family": "extended:previous_overlap",
            "kind": "categorical",
            "observed_draws": 2,
            "counts": [{"value": 0, "count": 1}, {"value": 1, "count": 1}],
        },
    }
    base = {"training_occurrences": 0, "training_opportunities": 3, "occurrence_rate": 0.0, "cutoff_percent": 0.0}
    rules = [
        {"id": 0, "feature": "legacy_match_max", "kind": "single", "active_for_prediction": True,
         "clauses": [{"feature": "legacy_match_max", "op": "ge", "threshold": 6}], **base},
        {"id": 1, "feature": "legacy_odd_count", "kind": "single", "active_for_prediction": True,
         "clauses": [{"feature": "legacy_odd_count", "op": "not_in", "values": [1, 2, 3, 4, 5]}], **base},
        {"id": 2, "feature": "legacy_sum", "kind": "single", "active_for_prediction": True,
         "clauses": [{"feature": "legacy_sum", "op": "gt", "threshold": 152}], **base},
        {"id": 3, "feature": "previous_overlap", "kind": "single", "active_for_prediction": True,
         "clauses": [{"feature": "previous_overlap", "op": "eq", "threshold": 6}], **base},
    ]
    raws = {0: 3, 1: raw_zero, 2: 1_000, 3: 1}
    marginals = {0: 3, 1: 175_560, 2: 900, 3: 0}
    diagnostics = {
        "total_combinations": TOTAL,
        "retained_combinations": TOTAL - sum(marginals.values()),
        "rules": [{"id": i, "raw_removed_count": raws[i], "marginal_removed_count": marginals[i]} for i in raws],
    }
    policy = {
        "strategy": "occurrence_exclusion",
        "prediction_round": 4,
        "context": {"history": history},
        "feature_statistics": statistics,
        "rules": rules,
    }
    odd = {k: math.comb(23, k) * math.comb(22, 6 - k) for k in range(7)}
    return policy, diagnostics, {"legacy_odd_count": odd}


@pytest.mark.unit
def test_build_ledger_shows_values_counts_and_exact_totals(tmp_path):
    policy, diagnostics, counts = _policy_and_diagnostics()
    lines, warnings = build_ledger(policy, diagnostics, tmp_path, static_counts=counts)
    text = "\n".join(lines)
    assert warnings == []
    # 홀수 0개(=짝수 6개)와 홀수 6개의 실제 제외 개수, 유지 값과 비율
    assert "제외 74,613개 (과거 0회)" in text
    assert "제외 100,947개 (과거 0회)" in text
    assert "유지" in text
    # 과거 당첨조합 3개 자체가 6개 일치 제외 대상
    assert "제외 3개 (과거 0회)" in text
    # 합계는 연속형이므로 범위 밖만 표시
    assert "152 초과 -> 1,000개(과거 0회)" in text
    # 직전 회차 겹침 6개는 이번 문맥의 초기하 개수 1개
    assert "제외 1개 (과거 0회)" in text
    assert f"남은 후보 {diagnostics['retained_combinations']:,}개" in lines[-2]


@pytest.mark.unit
def test_build_ledger_reports_mismatch_with_actual_filter(tmp_path):
    policy, diagnostics, counts = _policy_and_diagnostics(raw_zero=12_345)
    _, warnings = build_ledger(policy, diagnostics, tmp_path, static_counts=counts)
    assert any("불일치" in w and "12,345" in w for w in warnings)


@pytest.mark.unit
def test_build_ledger_skips_non_full_universe_and_other_strategies(tmp_path):
    policy, diagnostics, counts = _policy_and_diagnostics()
    diagnostics["total_combinations"] = 30_000
    lines, _ = build_ledger(policy, diagnostics, tmp_path, static_counts=counts)
    assert len(lines) == 1 and "생략" in lines[0]
    policy["strategy"] = "joint_occurrence"
    lines, _ = build_ledger(policy, diagnostics, tmp_path, static_counts=counts)
    assert len(lines) == 1 and "지원하지 않습니다" in lines[0]


@pytest.mark.unit
def test_log_pattern_ledger_failure_is_a_visible_warning(caplog):
    logger = logging.getLogger("ledger-test")
    with caplog.at_level(logging.WARNING, logger="ledger-test"):
        broken_policy = {"strategy": "occurrence_exclusion"}  # feature_statistics 누락 -> KeyError
        assert ledger.log_pattern_ledger(logger, broken_policy, {"total_combinations": TOTAL}, ".") is False
    assert "[패턴 장부] 표시 실패" in caplog.text


@pytest.mark.unit
def test_static_value_counts_uses_cache(tmp_path, monkeypatch):
    combos = np.asarray(list(combinations(range(1, 46), 6))[:5_000], dtype=np.int16)
    first = static_value_counts(["legacy_odd_count", "odd_count"], tmp_path, combos=combos, chunk_size=1_000)
    assert sum(first["odd_count"].values()) == len(combos)
    assert first["odd_count"] == first["legacy_odd_count"]

    def fail(*args, **kwargs):
        raise AssertionError("캐시가 있으면 다시 세지 않아야 합니다")

    monkeypatch.setattr("src.core.occurrence_patterns.static_values", fail)
    again = static_value_counts(["odd_count"], tmp_path, combos=combos)
    assert again["odd_count"] == first["odd_count"]


@pytest.mark.unit
def test_pool_logs_ledger_only_for_production(monkeypatch, tmp_path):
    from src.core.historical_pool_predictor import HistoricalPoolPredictor

    calls = []
    monkeypatch.setattr(ledger, "log_pattern_ledger", lambda *args: calls.append(args) or True)
    predictor = object.__new__(HistoricalPoolPredictor)
    predictor.logger = logging.getLogger("ledger-pool-test")
    predictor.policy_cache_dir = tmp_path
    predictor._train_until = 3
    predictor._historical_policy = {"strategy": "occurrence_exclusion", "rules": []}
    predictor._pool_filter_diagnostics = {
        "total_combinations": TOTAL,
        "rejected_combinations": 0,
        "retained_combinations": TOTAL,
        "rules": [],
    }
    predictor._requested_train_until = None
    predictor._log_historical_pool()
    assert len(calls) == 1
    predictor._requested_train_until = 3
    predictor._log_historical_pool()
    assert len(calls) == 1
