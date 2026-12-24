"""풀을 만들 때마다 로그에 남기는 패턴 장부.

패턴(특징)마다 값별로 [당첨 이력 횟수 | 800만 조합 중 개수 | 비율 | 판정]을 보여준다.
- 비율 = 당첨 비율 / 800만 조합 비율. 1.00이면 조합이 차지하는 몫만큼 당첨이 나온 값이고,
  1 미만이면 덜 나온 값, 1 초과면 더 나온 값이다. 과거 비율은 미래 확률이 아니다.
- 제외 개수는 실제 필터가 800만 조합을 전수 대조해 센 값(풀 진단의 raw/marginal)이다.
  장부가 따로 센 값과 다르면 경고를 남긴다(표시와 실제 동작이 어긋나지 않게).
- 정적 특징의 값별 800만 개수는 회차와 무관하므로 1회 계산 후 캐시한다.
- 직전 회차 겹침 같은 시간 특징은 이번 회차 문맥의 초기하 개수와, 각 회차 당시 문맥의
  무작위 기대 횟수로 비교한다. 과거 당첨번호와의 최대 일치도 회차마다 그 이전 회차만으로 센다.
"""

import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np

TOTAL = math.comb(45, 6)
LEDGER_VERSION = 1
MATCH_FEATURES = ("history_max_match", "legacy_match_max")
# 사용자 로그에 익숙한 순서의 핵심 패턴은 값마다 한 줄씩 전체 표로 보여준다.
FULL_TABLE_FEATURES = frozenset(
    {
        "legacy_match_max",
        "legacy_odd_count",
        "legacy_consecutive_max",
        "legacy_same_last_digit_max",
        "legacy_arithmetic_max",
        "previous_overlap",
    }
)
_SOURCES = (
    "occurrence_patterns.py",
    "historical_filter_features.py",
    "legacy_occurrence_patterns.py",
    "extremeness_scorer.py",
)
_CHOOSE = np.asarray([[math.comb(n, k) for k in range(7)] for n in range(46)], dtype=np.int64)
_KEEP5 = np.asarray(list(combinations(range(6), 5)))
_KEEP4 = np.asarray(list(combinations(range(6), 4)))
_PAIRS39 = np.asarray(list(combinations(range(39), 2)))
_OP_TEXT = {"lt": "미만", "le": "이하", "gt": "초과", "ge": "이상"}

_LABELS = {
    "legacy_match_max": "과거 당첨번호와 최대 일치 (옛 매치 필터)",
    "legacy_odd_count": "홀수 개수 (옛 홀짝 필터)",
    "legacy_even_count": "짝수 개수 (옛 홀짝 필터)",
    "legacy_consecutive_max": "연속번호 최장 길이 (옛 연속 필터)",
    "legacy_min_gap": "인접 번호 최소 간격 (옛 연속 필터)",
    "legacy_sum": "번호 합계 (옛 합계 필터)",
    "legacy_same_last_digit_max": "같은 끝자리 최대 개수 (옛 끝자리 필터)",
    "legacy_max_gap": "인접 번호 최대 간격 (옛 최대간격 필터)",
    "legacy_section_max": "1~15/16~30/31~45 구간 최대 점유 (옛 구간 필터)",
    "legacy_average": "번호 평균 (옛 평균 필터)",
    "legacy_arithmetic_max": "등차수열 최장 길이 (옛 등차 필터)",
    "legacy_geometric_max": "같은 배수로 커지는 번호 개수 (옛 등비 필터)",
    "legacy_prime_count": "소수 개수 (옛 소수 필터)",
    "legacy_digit_sum": "자릿수 합 (옛 자릿수합 필터)",
    "legacy_digit_sum_range": "번호마다 자리 숫자를 더한 값의 최대와 최소 차이 (옛 자릿수합 필터)",
    "legacy_std_dev": "표준편차 (옛 산포 필터)",
    "legacy_variance": "분산 (옛 산포 필터)",
    "legacy_dispersion_min_gap": "인접 최소 간격 (옛 산포 필터)",
    "legacy_dispersion_max_gap": "인접 최대 간격 (옛 산포 필터)",
    "legacy_avg_gap": "인접 간격 평균 (옛 산포 필터)",
    "legacy_outlier_count": "나머지와 동떨어진 번호 개수 (옛 이상치 필터)",
    "legacy_quadrant_max": "1~11, 12~22, 23~33, 34~45 가운데 한쪽에 몰린 개수 (옛 사분면 필터)",
    "legacy_ac_value": "AC값 (옛 AC 필터)",
    "sum": "번호 합계",
    "odd_count": "홀수 개수",
    "max_gap": "이웃 번호의 가장 큰 간격",
    "range": "가장 큰 번호와 가장 작은 번호의 차이",
    "std_x10": "번호가 퍼진 정도(표준편차의 10배)",
    "ac_value": "서로 다른 차이의 수(AC값)",
    "prime_count": "소수 개수",
    "distinct_last_digits": "서로 다른 끝수의 수",
    "max_consecutive": "이어진 번호 개수",
    "max_same_last_digit": "끝수가 같은 번호 개수",
    "max_section_occupancy": "색이 같은 공 개수",
    "digit_sum": "모든 자리 숫자의 합",
    "low_count": "22 이하 번호 개수",
    "max_multiple_count": "한 수(3~7)의 배수로 몰린 개수",
    "max_arithmetic_length": "같은 간격으로 놓인 번호 개수",
    "geometric_triples": "같은 배수로 커지는 세 번호 묶음의 수",
    "min_gap": "이웃 번호의 가장 작은 간격",
    "gap_square_sum": "이웃 간격을 제곱해 더한 값",
    "adjacent_pairs": "바로 이웃한 번호 짝의 수",
    "mirror_pairs": "합이 46인 번호 짝의 수",
    "square_count": "제곱수(1, 4, 9, 16, 25, 36) 개수",
    "section15_max": "1~15, 16~30, 31~45 가운데 한쪽에 몰린 개수",
    "section10_distinct": "나온 공 색의 수",
    "end_digit_sum": "끝수의 합",
    "middle_sum": "가운데 두 번호의 합",
    "edge_sum": "가장 작은 번호와 가장 큰 번호의 합",
    "residue3_max": "3으로 나눈 나머지가 같은 번호 개수",
    "residue4_max": "4로 나눈 나머지가 같은 번호 개수",
    "previous_overlap": "직전 회차와 겹치는 개수",
    "lag2_overlap": "2회 전과 겹치는 개수",
    "lag3_overlap": "3회 전과 겹치는 개수",
    "recent5_overlap": "최근 5회에 나온 번호와 겹치는 개수",
    "recent10_overlap": "최근 10회에 나온 번호와 겹치는 개수",
    "history_max_match": "과거 당첨번호와 최대 일치",
}
for _step in range(2, 45):
    _LABELS[f"legacy_fixed_step_{_step}"] = f"{_step}씩 이어진 번호 개수 (옛 고정간격 필터)"
for _base in (2, 3, 4, 5):
    _LABELS[f"legacy_multiple_{_base}"] = f"{_base}의 배수 개수 (옛 배수 필터)"
for _section in range(1, 6):
    _low, _high = 10 * _section - 9, min(10 * _section, 45)
    _LABELS[f"legacy_ten_section_{_section}"] = f"{_low}~{_high} 번호 개수 (옛 10단위 필터)"
    _LABELS[f"section_{_section}"] = f"{_low}~{_high} 번호 개수"
for _divisor in (3, 4, 5, 7):
    _LABELS[f"multiple_{_divisor}"] = f"{_divisor}의 배수 개수"


def label(name):
    return _LABELS.get(name, name)


def _value_text(value):
    if isinstance(value, float) and not value.is_integer():
        return f"{value:.4g}"
    return str(int(value)) if isinstance(value, (int, float)) else str(value)


def _source_hash():
    core = Path(__file__).resolve().parent
    digest = hashlib.sha256(f"ledger-v{LEDGER_VERSION}".encode())
    for name in _SOURCES:
        digest.update(hashlib.sha256((core / name).read_bytes()).digest())
    return digest.hexdigest()


def static_value_counts(names, cache_dir, logger=None, chunk_size=500_000, combos=None):
    """정적 개수형 특징의 값별 800만 조합 개수. 특징 코드가 바뀔 때만 다시 센다.

    ``combos``를 주지 않으면 전체 8,145,060개 조합을 센다(테스트만 작은 목록을 넘긴다).
    """
    names = sorted(set(names))
    if not names:
        return {}
    expected_total = TOTAL if combos is None else len(combos)
    path = Path(cache_dir) / "combo_value_counts.json"
    key = _source_hash()
    saved = {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("source_hash") == key and payload.get("total") == expected_total:
            saved = payload["counts"]
            if set(names) <= set(saved):
                return {n: {int(v): int(c) for v, c in saved[n].items()} for n in names}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        saved = {}

    from src.core.extremeness_scorer import ExtremenessScorer
    from src.core.legacy_occurrence_patterns import LEGACY_NAMES, legacy_pattern_values
    from src.core.occurrence_patterns import static_values

    missing = [n for n in names if n not in saved]
    legacy = [n for n in missing if n in LEGACY_NAMES]
    extended = [n for n in missing if n not in LEGACY_NAMES]
    if logger is not None:
        logger.info("[패턴 장부] 값별 800만 조합 개수 계산 %s개 특징 (특징 코드가 바뀔 때만 1회)", len(missing))
    started = time.time()
    if combos is None:
        combos = ExtremenessScorer.all_combinations()
    counts = {n: {} for n in missing}
    for start in range(0, len(combos), chunk_size):
        chunk = combos[start : start + chunk_size]
        values = {}
        if extended:
            values.update(static_values(chunk, extended))
        if legacy:
            values.update(legacy_pattern_values(chunk, (), legacy))
        for name in missing:
            unique, freq = np.unique(np.asarray(values[name]), return_counts=True)
            bucket = counts[name]
            for value, count in zip(unique.tolist(), freq.tolist()):
                bucket[int(value)] = bucket.get(int(value), 0) + int(count)
    for name, bucket in counts.items():
        if sum(bucket.values()) != expected_total:
            raise RuntimeError(f"{name} 값별 개수 합계가 전체 조합 수와 다릅니다")
    merged = {**{n: {int(v): int(c) for v, c in b.items()} for n, b in saved.items()}, **counts}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            {
                "source_hash": key,
                "total": expected_total,
                "counts": {n: {str(v): c for v, c in b.items()} for n, b in merged.items()},
            },
            ensure_ascii=True,
        )
        temporary = path.with_suffix(".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        if logger is not None:
            logger.warning("[패턴 장부] 값별 개수 캐시 저장 생략: %s", exc)
    if logger is not None:
        logger.info("[패턴 장부] 값별 800만 조합 개수 계산 완료 (%.1f초)", time.time() - started)
    return {n: merged[n] for n in names}


def overlap_counts(reference_size):
    """고정된 번호 m개와 k개 겹치는 조합 수 (초기하, k=0..6)."""
    m = int(reference_size)
    return {k: math.comb(m, k) * math.comb(45 - m, 6 - k) for k in range(7) if math.comb(m, k) * math.comb(45 - m, 6 - k)}


def _segments(history):
    """운영 시간 특징과 같게, 회차가 빠진 곳에서 연속 문맥을 끊는다."""
    segment = []
    for index, (round_num, ticket) in enumerate(history):
        if index and round_num != history[index - 1][0] + 1:
            segment = []
        yield index, list(segment)
        segment.append(ticket)


def _reference_size(segment, lag, width):
    if len(segment) < lag:
        return None
    if width == 1:
        return 6
    return len(np.unique(np.concatenate(segment[-width:])))


def temporal_expectations(history, lag, width):
    """각 회차 당시 문맥에서의 무작위 기대 횟수와, 다음 회차 문맥의 번호 수."""
    expected = {}
    for _, segment in _segments(history):
        size = _reference_size(segment, lag, width)
        if size is None:
            continue
        for k, count in overlap_counts(size).items():
            expected[k] = expected.get(k, 0.0) + count / TOTAL
    current = []
    for index, (round_num, ticket) in enumerate(history):
        if index and round_num != history[index - 1][0] + 1:
            current = []
        current.append(ticket)
    return expected, _reference_size(current, lag, width)


def _rank(rows):
    rows = np.sort(np.asarray(rows, dtype=np.int64), axis=1)
    return sum(_CHOOSE[rows[:, i] - 1, i + 1] for i in range(6))


def match_neighborhoods(tickets):
    """과거 당첨조합과 6/5/4개 이상 겹치는 800만 조합 수와, 회차별 무작위 기대 횟수.

    회차 j의 기대값에는 j보다 앞선 회차들로 만든 영역의 비율만 쓴다(운영 정의와 동일).
    """
    covered = {k: np.zeros(TOTAL, dtype=bool) for k in (6, 5, 4)}
    counts = {6: 0, 5: 0, 4: 0}
    expected = {6: 0.0, 5: 0.0, 4: 0.0}
    numbers = np.arange(1, 46)
    for j, ticket in enumerate(np.asarray(tickets, dtype=np.int64)):
        if j:
            for k in counts:
                expected[k] += counts[k] / TOTAL
        ticket = np.sort(ticket)
        others = np.setdiff1d(numbers, ticket)
        exact6 = _rank(ticket[None, :])
        base5 = ticket[_KEEP5]
        exact5 = _rank(np.concatenate([np.repeat(base5, len(others), 0), np.tile(others, len(base5))[:, None]], 1))
        base4 = ticket[_KEEP4]
        pairs = others[_PAIRS39]
        exact4 = _rank(np.concatenate([np.repeat(base4, len(pairs), 0), np.tile(pairs, (len(base4), 1))], 1))
        for k, ranks in ((6, exact6), (5, np.concatenate([exact6, exact5])), (4, np.concatenate([exact6, exact5, exact4]))):
            new = ranks[~covered[k][ranks]]
            covered[k][new] = True
            counts[k] += len(new)
    return counts, expected


def _winner_counts(statistics):
    return {item["value"]: int(item["count"]) for item in statistics["counts"]}


def _ratio_text(ratio):
    return " -  " if ratio is None else f"{ratio:4.2f}"


class _Builder:
    def __init__(self, policy, diagnostics, static_counts, match_info, temporal_info):
        self.policy = policy
        self.diagnostics = diagnostics
        self.static_counts = static_counts
        self.match_info = match_info
        self.temporal_info = temporal_info
        self.lines, self.warnings = [], []
        rules = {int(r["id"]): r for r in diagnostics["rules"]}
        self.by_feature = {}
        for rule in policy["rules"]:
            merged = {**rule, **rules.get(int(rule["id"]), {})}
            self.by_feature.setdefault(rule["feature"], []).append(merged)

    def add(self, text):
        self.lines.append(text)

    def warn(self, name, what, actual, ledger):
        self.warnings.append(
            f"[패턴 장부][불일치] {label(name)} {what}: 실제 필터 {actual:,}개, 장부 계산 {ledger:,}개"
        )

    def value_counts(self, name):
        from src.core.occurrence_patterns import TEMPORAL_NAMES

        if name in TEMPORAL_NAMES:
            _, size = self.temporal_info[name]
            return overlap_counts(size) if size is not None else None
        return self.static_counts.get(name)

    def categorical(self, name, stats, remaining_after, marginal):
        from src.core.occurrence_patterns import TEMPORAL_NAMES

        winners = _winner_counts(stats)
        observed = int(stats["observed_draws"])
        counts = self.value_counts(name)
        temporal = name in TEMPORAL_NAMES
        header = f"[패턴] {label(name)} [{stats['family']}] 당첨 {observed:,}회"
        if counts is None:
            self.add(header + " | 이번 회차 문맥을 알 수 없어 적용 안 함")
            return 0
        expected = self.temporal_info[name][0] if temporal else None
        excluded, reasons = set(), {}
        for rule in self.by_feature.get(name, []):
            if not rule["active_for_prediction"]:
                continue
            clause = rule["clauses"][0]
            if clause["op"] == "eq":
                values = [clause["threshold"]]
            elif clause["op"] == "not_in":
                values = [v for v in counts if v not in set(clause["values"])]
            else:
                continue
            ledger = sum(counts.get(v, 0) for v in values)
            raw = int(rule.get("raw_removed_count", ledger))
            if raw != ledger:
                self.warn(name, f"규칙 {clause['op']} {values}", raw, ledger)
            for value in values:
                excluded.add(value)
                if rule["kind"] == "repeat":
                    reasons[value] = (
                        f"직전 {rule['length']}회 연속 {_value_text(value)} -> 다음도 {_value_text(value)}: "
                        f"과거 {rule['training_occurrences']}/{rule['training_opportunities']}회"
                    )
                elif rule["training_occurrences"]:
                    reasons.setdefault(
                        value,
                        f"과거 {rule['training_occurrences']}회 {100 * rule['occurrence_rate']:.2f}% "
                        f"<= 기준 {rule['cutoff_percent']:.1f}%",
                    )
                else:
                    reasons.setdefault(value, "과거 0회")
        values = sorted(set(counts) | set(winners))

        def ratio(value):
            won = winners.get(value, 0)
            if temporal:
                base = expected.get(value, 0.0)
                return won / base if base else None
            share = counts.get(value, 0) / TOTAL
            return (won / observed) / share if share and observed else None

        standalone = sum(counts.get(v, 0) for v in excluded)
        if name in FULL_TABLE_FEATURES:
            self.add(header)
            if temporal:
                self.add("     값 |       당첨      | 무작위 기대 | 비율 | 800만 중 조합(이번 회차 기준) | 판정")
            else:
                self.add("     값 |       당첨      |     800만 중 조합     | 비율 | 판정")
            for value in values:
                won, combos = winners.get(value, 0), counts.get(value, 0)
                verdict = f"제외 {combos:,}개 ({reasons[value]})" if value in excluded else "유지"
                if temporal:
                    self.add(
                        f"   {_value_text(value):>4} | {won:>5}회 {100 * won / observed:6.2f}% | "
                        f"{expected.get(value, 0.0):9.1f}회 | {_ratio_text(ratio(value))} | "
                        f"{combos:>10,}개 {100 * combos / TOTAL:7.3f}% | {verdict}"
                    )
                else:
                    self.add(
                        f"   {_value_text(value):>4} | {won:>5}회 {100 * won / observed:6.2f}% | "
                        f"{combos:>10,}개 {100 * combos / TOTAL:7.3f}% | {_ratio_text(ratio(value))} | {verdict}"
                    )
        else:
            self.add(header)
            if excluded:
                parts = [
                    f"{_value_text(v)} -> {counts.get(v, 0):,}개({reasons[v]})" for v in sorted(excluded)
                ]
                self.add("   제외: " + " | ".join(parts))
            kept = [f"{_value_text(v)}:{_ratio_text(ratio(v)).strip()}" for v in values if v not in excluded]
            self.add(("   유지(값:비율) " + " ".join(kept)) if kept else "   유지 값 없음")
        self._footer(standalone, marginal, remaining_after)
        return standalone

    def tail(self, name, stats, remaining_after, marginal):
        winners = _winner_counts(stats)
        observed = int(stats["observed_draws"])
        seen = sorted(winners)
        header = (
            f"[패턴] {label(name)} [{stats['family']}] 당첨 {observed:,}회, "
            f"당첨 범위 {_value_text(seen[0])}~{_value_text(seen[-1])}"
            if seen
            else f"[패턴] {label(name)} [{stats['family']}] 당첨 기록 없음"
        )
        self.add(header)
        lower, upper, parts = 0, 0, []
        for rule in self.by_feature.get(name, []):
            if not rule["active_for_prediction"]:
                continue
            clause = rule["clauses"][0]
            raw = int(rule.get("raw_removed_count", 0))
            if rule["training_occurrences"]:
                why = (
                    f"과거 {rule['training_occurrences']}회 {100 * rule['occurrence_rate']:.2f}% "
                    f"<= 기준 {rule['cutoff_percent']:.1f}%"
                )
            else:
                why = "과거 0회"
            parts.append(f"{_value_text(clause['threshold'])} {_OP_TEXT[clause['op']]} -> {raw:,}개({why})")
            if clause["op"] in ("lt", "le"):
                lower = max(lower, raw)
            else:
                upper = max(upper, raw)
        self.add("   제외: " + (" | ".join(parts) if parts else "없음"))
        standalone = min(lower + upper, TOTAL)
        self._footer(standalone, marginal, remaining_after)
        return standalone

    def match(self, name, stats, remaining_after, marginal):
        winners = _winner_counts(stats)
        observed = int(stats["observed_draws"])
        counts, expected = self.match_info
        active = {
            int(r["clauses"][0]["threshold"]): r for r in self.by_feature.get(name, []) if r["active_for_prediction"]
        }
        self.add(f"[패턴] {label(name)} [{stats['family']}] 이전 회차와 비교 가능한 당첨 {observed:,}회")
        self.add("   기준     |  당첨  | 무작위 기대 | 비율 |     800만 중 조합     | 판정")
        standalone = 0
        for k in (6, 5, 4):
            won = sum(c for v, c in winners.items() if v >= k)
            base = expected[k]
            rule = active.get(k)
            if rule is not None:
                raw = int(rule.get("raw_removed_count", counts[k]))
                if raw != counts[k]:
                    self.warn(name, f"{k}개 이상", raw, counts[k])
                standalone = max(standalone, raw)
                why = "과거 0회" if not won else f"과거 {won}회 <= 기준 {rule['cutoff_percent']:.1f}%"
                verdict = f"제외 {raw:,}개 ({why})"
            else:
                verdict = "유지"
            # 한글은 두 칸 폭이라 글자 수 기준 정렬 대신 고정 문자열로 맞춘다.
            text = "6개     " if k == 6 else f"{k}개 이상"
            self.add(
                f"   {text} | {won:>5}회 | {base:9.1f}회 | {_ratio_text(won / base if base else None)} | "
                f"{counts[k]:>10,}개 {100 * counts[k] / TOTAL:6.2f}% | {verdict}"
            )
        rule3 = active.get(3)
        if rule3 is not None:
            raw = int(rule3.get("raw_removed_count", 0))
            standalone = max(standalone, raw)
            self.add(f"   3개 이상 | 제외 {raw:,}개 (기준 {rule3['cutoff_percent']:.1f}%)")
        self._footer(standalone, marginal, remaining_after)
        return standalone

    def _footer(self, standalone, marginal, remaining_after):
        self.add(
            f"   => 이 패턴 제외 {standalone:,}개 (앞 패턴과 겹친 것 빼고 새로 {marginal:,}개) | 남은 후보 {remaining_after:,}개"
        )

    def build(self):
        statistics = self.policy["feature_statistics"]
        rules = self.policy["rules"]
        history = self.policy["context"]["history"]
        repeat_selected = sum(r["kind"] == "repeat" for r in rules)
        repeat_active = sum(r["kind"] == "repeat" and r["active_for_prediction"] for r in rules)
        self.add("=" * 72)
        self.add(
            f"[패턴 장부] {self.policy['prediction_round']}회 예측용 | {history[0][0]}~{history[-1][0]}회 당첨 "
            f"{len(history):,}회 기준 | 800만 조합 {TOTAL:,}개 | 특징 {len(statistics)}개"
        )
        self.add(
            f"[패턴 장부] 규칙 {len(rules)}개 중 이번 회차 적용 {sum(r['active_for_prediction'] for r in rules)}개 "
            f"(연속 문맥 규칙 {repeat_selected}개 중 적용 {repeat_active}개)"
        )
        self.add(
            "[패턴 장부] 비율 = 당첨 비율 / 800만 조합 비율 (1.00 = 조합 몫만큼 나옴, 1 미만 = 덜 나옴, "
            "1 초과 = 더 나옴). 제외 개수는 실제 필터의 전수 대조 값"
        )
        remaining = TOTAL
        for name, stats in statistics.items():
            marginal = sum(int(r.get("marginal_removed_count", 0)) for r in self.by_feature.get(name, []))
            remaining -= marginal
            if name in MATCH_FEATURES:
                self.match(name, stats, remaining, marginal)
            elif stats["kind"] == "categorical":
                self.categorical(name, stats, remaining, marginal)
            else:
                self.tail(name, stats, remaining, marginal)
        retained = int(self.diagnostics["retained_combinations"])
        if remaining != retained:
            self.warnings.append(
                f"[패턴 장부][불일치] 패턴별 추가 제외 합계로 계산한 남은 후보 {remaining:,}개 != 실제 풀 {retained:,}개"
            )
        removed = TOTAL - retained
        self.add(
            f"[패턴 장부] 합계: 800만 조합 중 {removed:,}개 제외 ({100 * removed / TOTAL:.3f}%), "
            f"남은 후보 {retained:,}개 ({100 * retained / TOTAL:.3f}%)"
        )
        self.add("=" * 72)
        return self.lines, self.warnings


def build_ledger(policy, diagnostics, cache_dir, logger=None, static_counts=None):
    """장부 줄 목록과 불일치 경고 목록을 만든다. 전체 800만 조합 풀에만 쓴다."""
    from src.core.occurrence_patterns import TEMPORAL_NAMES, temporal_definitions

    if policy.get("strategy") != "occurrence_exclusion":
        return [f"[패턴 장부] 전략 {policy.get('strategy')}는 값별 장부를 지원하지 않습니다"], []
    total = int(diagnostics.get("total_combinations", diagnostics.get("input_combinations", 0)))
    if total != TOTAL:
        return [f"[패턴 장부] 전체 800만 조합이 아닌 후보 {total:,}개라 값별 장부를 생략합니다"], []
    statistics = policy["feature_statistics"]
    history = [(int(r), np.asarray(t, dtype=np.int64)) for r, t in policy["context"]["history"]]
    static_names = [
        n for n, s in statistics.items() if s["kind"] == "categorical" and n not in TEMPORAL_NAMES
    ]
    if static_counts is None:
        static_counts = static_value_counts(static_names, cache_dir, logger=logger)
    match_info = None
    if set(MATCH_FEATURES) & set(statistics):
        match_info = match_neighborhoods([ticket for _, ticket in history])
    temporal_info = {
        name: temporal_expectations(history, lag, width)
        for name, lag, width in temporal_definitions()
        if name in statistics
    }
    return _Builder(policy, diagnostics, static_counts, match_info, temporal_info).build()


def log_pattern_ledger(logger, policy, diagnostics, cache_dir):
    """장부를 로그에 쓴다. 표시 실패가 예측을 막지 않되, 실패 사실은 경고로 남긴다."""
    try:
        lines, warnings = build_ledger(policy, diagnostics, cache_dir, logger=logger)
    except (ArithmeticError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("[패턴 장부] 표시 실패: %s: %s", type(exc).__name__, exc)
        return False
    for line in lines:
        logger.info(line)
    for warning in warnings:
        logger.warning(warning)
    return True


__all__ = [
    "build_ledger",
    "label",
    "log_pattern_ledger",
    "match_neighborhoods",
    "overlap_counts",
    "static_value_counts",
    "temporal_expectations",
]
