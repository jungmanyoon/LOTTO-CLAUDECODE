"""Integer pattern features for historical rarity policies and candidate masks.

This module performs no database or filesystem access. Feature arrays correspond
to input tickets; historical arrays correspond to ascending draw numbers. Dynamic
history features see only earlier consecutive draws. A gap starts a new history
segment, so a missing draw is never treated as an observed absence.

The registry is explicit about aggregates that replace older filter concepts;
``LEGACY_FILTER_NOTES`` documents where their meanings differ. In particular,
within-ticket consecutive numbers and consecutive-draw appearances are distinct.
"""

from collections import Counter
from itertools import combinations
from typing import Mapping, Optional, Sequence

import numpy as np

from src.core.extremeness_scorer import PRIMES_1_45


FEATURE_NAMES = (
    "sum",
    "odd_count",
    "max_gap",
    "range",
    "std_x10",
    "ac_value",
    "prime_count",
    "distinct_last_digits",
    "max_consecutive",
    "max_same_last_digit",
    "max_section_occupancy",
    "digit_sum",
    "low_count",
    "max_multiple_count",
    "max_arithmetic_length",
    "geometric_triples",
    "previous_overlap",
    "max_streak_extension",
)

FEATURE_DESCRIPTIONS = {
    "sum": "6개 번호의 합계. 평균은 합계/6이므로 별도 중복 필터로 세지 않습니다.",
    "odd_count": "홀수 번호 개수(0~6).",
    "max_gap": "정렬한 인접 번호 사이의 최대 간격.",
    "range": "최대 번호와 최소 번호의 차이.",
    "std_x10": "6개 번호의 모집단 표준편차에 10을 곱하고 가장 가까운 정수로 반올림한 값.",
    "ac_value": "번호 쌍의 서로 다른 양의 차이 개수에서 5를 뺀 AC 값.",
    "prime_count": "소수 번호 개수. 1은 소수가 아닙니다.",
    "distinct_last_digits": "서로 다른 일의 자리 숫자 개수.",
    "max_consecutive": "한 조합 안에서 1씩 이어지는 숫자의 최장 길이. 회차 간 연속 출현과 다릅니다.",
    "max_same_last_digit": "같은 일의 자리 숫자를 가진 번호의 최대 개수.",
    "max_section_occupancy": "1~10, 11~20, 21~30, 31~40, 41~45 다섯 구간 중 최대 번호 개수.",
    "digit_sum": "6개 번호의 십의 자리와 일의 자리 숫자를 모두 더한 값.",
    "low_count": "1~22 번호 개수(0~6).",
    "max_multiple_count": "3, 4, 5, 6, 7 각각의 배수 개수 중 최댓값.",
    "max_arithmetic_length": "양의 공차가 같은 등차수열로 고를 수 있는 번호의 최장 길이.",
    "geometric_triples": "a<b<c인 세 번호 중 a*c=b*b를 만족하는 등비 삼중항 개수.",
    "previous_overlap": "직전 회차의 당첨번호와 겹치는 번호 개수. 과거 전체와의 최대 일치가 아닙니다.",
    "max_streak_extension": "이 조합이 다음에 추첨될 경우, 포함 번호 중 최장 회차 연속 출현 길이.",
}

# The original 16 names in FilterCore, excluding later optional analytics.
LEGACY_FILTER_MAPPING = {
    "match": ("previous_overlap",),
    "odd_even": ("odd_count",),
    "consecutive": ("max_consecutive",),
    "sum_range": ("sum",),
    "fixed_step": ("max_arithmetic_length",),
    "last_digit": ("distinct_last_digits", "max_same_last_digit"),
    "max_gap": ("max_gap",),
    "section": ("max_section_occupancy",),
    "average": ("sum",),
    "multiple": ("max_multiple_count",),
    "ten_section": ("max_section_occupancy",),
    "arithmetic_sequence": ("max_arithmetic_length",),
    "geometric_sequence": ("geometric_triples",),
    "prime_composite": ("prime_count",),
    "digit_sum": ("digit_sum",),
    "dispersion": ("std_x10", "range", "max_gap"),
}

LEGACY_FILTER_NOTES = {
    "match": "직전 회차만 비교합니다. 옛 필터의 과거 전체 최대 일치 검사와 동일하지 않습니다.",
    "odd_even": "홀수 개수가 정해지면 짝수 개수는 6에서 뺀 값입니다.",
    "consecutive": "조합 안의 숫자 연속성입니다. 회차 간 연속 출현은 max_streak_extension으로 구분합니다.",
    "sum_range": "관측 합계를 제공하며 제외 범위는 별도 정책이 정합니다.",
    "fixed_step": "공차별 제한 대신 모든 양의 공차의 최장 등차 길이를 집계합니다.",
    "last_digit": "끝자리별 개별 구성 대신 종류 수와 최대 중복 수를 집계합니다.",
    "max_gap": "정렬된 인접 번호 사이 최대 간격입니다.",
    "section": "옛 1~15/16~30/31~45 세 구간과 다릅니다. 새 특징은 명시한 다섯 구간입니다.",
    "average": "평균=합계/6이므로 sum과 완전히 중복됩니다. 별도 제거 효과로 합산하지 않습니다.",
    "multiple": "3~7 배수 개수의 최댓값이며, 각 제수별 제한을 그대로 재현하지는 않습니다.",
    "ten_section": "각 구간별 개별 제한 대신 다섯 구간 최대 점유를 집계합니다.",
    "arithmetic_sequence": "공차 1도 포함하는 최장 등차수열입니다. fixed_step과 중복 집계하지 않습니다.",
    "geometric_sequence": "등비수열 최장 길이가 아닌 서로 다른 등비 삼중항의 개수입니다.",
    "prime_composite": "소수 개수만 집계합니다. 1은 소수도 합성수도 아닙니다.",
    "digit_sum": "총 자릿수 합만 집계합니다. 개별 번호 자릿수 합의 범위는 별도 특징이 아닙니다.",
    "dispersion": "표준편차는 0.1 단위로 양자화합니다. 분산은 표준편차의 제곱이므로 중복입니다.",
}

DYNAMIC_FEATURES = frozenset({"previous_overlap", "max_streak_extension"})
STREAK_BASELINE = 6 / 45
STREAK_MIN_OPPORTUNITIES = 30
_PAIR_INDICES = tuple(combinations(range(6), 2))
_TRIPLE_INDICES = tuple(combinations(range(6), 3))
_PRIME_LOOKUP = np.array([n in PRIMES_1_45 for n in range(46)], dtype=np.int8)


def _feature_names(names) -> tuple:
    if names is None:
        return FEATURE_NAMES
    if isinstance(names, str):
        raise ValueError("names must be a sequence of feature names, not one string")
    try:
        selected = tuple(names)
    except TypeError as exc:
        raise ValueError("names must be a sequence of feature names") from exc
    if any(not isinstance(name, str) or name not in FEATURE_DESCRIPTIONS for name in selected):
        raise ValueError("Unknown historical filter feature")
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate historical filter feature names")
    return selected


def _as_combinations(combos) -> np.ndarray:
    """Validate before narrowing integer dtype, and never mutate the caller."""
    if not isinstance(combos, np.ndarray):
        converted = []
        try:
            for ticket in combos:
                numbers = [int(n) for n in ticket.split(",")] if isinstance(ticket, str) else list(ticket)
                if any(isinstance(n, (bool, np.bool_)) for n in numbers):
                    raise ValueError("Ticket numbers must be integers, not booleans")
                converted.append(numbers)
            combos = np.asarray(converted)
        except (TypeError, OverflowError) as exc:
            raise ValueError("Tickets must contain six distinct integers in 1..45") from exc
    if combos.size == 0 and combos.shape in {(0,), (0, 6)}:
        return np.empty((0, 6), dtype=np.int16)
    if combos.ndim != 2 or combos.shape[1] != 6 or combos.dtype.kind not in "iu":
        raise ValueError("Tickets must have shape (N, 6) and integer dtype")
    if np.any(combos < 1) or np.any(combos > 45):
        raise ValueError("Ticket numbers must be in 1..45")
    ordered = np.sort(combos.astype(np.int16), axis=1)
    if np.any(np.diff(ordered, axis=1) == 0):
        raise ValueError("A ticket must contain six distinct numbers")
    return ordered


def _context_values(context: Optional[Mapping]) -> tuple:
    if context is None:
        return (), np.zeros(46, dtype=np.int64)
    if not isinstance(context, Mapping):
        raise ValueError("context must be a mapping")
    previous = context.get("previous_numbers", ())
    if previous is None:
        raise ValueError("previous_numbers must contain six numbers or be empty")
    try:
        previous = tuple(previous)
    except TypeError as exc:
        raise ValueError("previous_numbers must contain six numbers or be empty") from exc
    if previous:
        previous = tuple(int(n) for n in _as_combinations([previous])[0])
    streaks = np.asarray(context.get("streaks", np.zeros(46, dtype=np.int64)))
    if streaks.shape != (46,) or streaks.dtype.kind not in "iu":
        raise ValueError("streaks must be a 46-element integer array indexed by number")
    if np.any(streaks < 0) or streaks[0] != 0 or np.any(streaks >= np.iinfo(np.int64).max):
        raise ValueError("streaks must be nonnegative with a zero sentinel at index 0")
    return previous, streaks.astype(np.int64, copy=False)


def _arithmetic_lengths(ordered: np.ndarray) -> np.ndarray:
    """Vectorized dynamic programming over the 15 possible final-number pairs."""
    count = len(ordered)
    lengths = np.full((count, 6, 6), 2, dtype=np.int8)
    best = np.full(count, 2, dtype=np.int16)
    for right in range(2, 6):
        for middle in range(1, right):
            for left in range(middle):
                extends = ordered[:, left] + ordered[:, right] == 2 * ordered[:, middle]
                candidate = np.where(extends, lengths[:, left, middle] + 1, 2)
                lengths[:, middle, right] = np.maximum(lengths[:, middle, right], candidate)
            best = np.maximum(best, lengths[:, middle, right])
    return best


def compute_features(combos, context=None, names=None) -> dict:
    """Return requested integer feature arrays without computing other groups.

    ``combos`` is (N, 6) integers or a sequence of comma-separated tickets.
    ``context`` describes the immediately preceding observed draw; its streaks
    are indexed 1..45 in a 46-element array. With no context, previous overlap is
    zero and any selected number begins a streak of length one. ``std_x10`` uses
    NumPy nearest-even rounding after multiplying population standard deviation
    by ten. Caller-owned arrays are never mutated.
    """
    selected = _feature_names(names)
    ordered = _as_combinations(combos)
    wanted = set(selected)
    dynamic_context = _context_values(context) if wanted & DYNAMIC_FEATURES else None
    count = len(ordered)
    output = {}
    if not selected:
        return output
    if count == 0:
        return {name: np.empty(0, dtype=np.int64) for name in selected}
    if "sum" in wanted:
        output["sum"] = ordered.sum(axis=1)
    if "odd_count" in wanted:
        output["odd_count"] = (ordered % 2).sum(axis=1)
    if wanted & {"max_gap", "max_consecutive"}:
        gaps = np.diff(ordered, axis=1)
        if "max_gap" in wanted:
            output["max_gap"] = gaps.max(axis=1)
        if "max_consecutive" in wanted:
            best = current = np.ones(count, dtype=np.int16)
            for column in range(5):
                current = np.where(gaps[:, column] == 1, current + 1, 1)
                best = np.maximum(best, current)
            output["max_consecutive"] = best
    if "range" in wanted:
        output["range"] = ordered[:, -1] - ordered[:, 0]
    if "std_x10" in wanted:
        output["std_x10"] = np.rint(10 * ordered.std(axis=1)).astype(np.int16)
    if "ac_value" in wanted:
        differences = np.column_stack([ordered[:, j] - ordered[:, i] for i, j in _PAIR_INDICES])
        differences.sort(axis=1)
        output["ac_value"] = (np.diff(differences, axis=1) != 0).sum(axis=1) - 4
    if "prime_count" in wanted:
        output["prime_count"] = _PRIME_LOOKUP[ordered].sum(axis=1)
    if wanted & {"distinct_last_digits", "max_same_last_digit", "digit_sum"}:
        last_digits = ordered % 10
        if "distinct_last_digits" in wanted:
            sorted_digits = np.sort(last_digits, axis=1)
            output["distinct_last_digits"] = 1 + (np.diff(sorted_digits, axis=1) != 0).sum(axis=1)
        if "max_same_last_digit" in wanted:
            maximum = np.zeros(count, dtype=np.int16)
            for digit in range(10):
                maximum = np.maximum(maximum, (last_digits == digit).sum(axis=1))
            output["max_same_last_digit"] = maximum
        if "digit_sum" in wanted:
            output["digit_sum"] = (ordered // 10 + last_digits).sum(axis=1)
    if "max_section_occupancy" in wanted:
        sections = (ordered - 1) // 10
        maximum = np.zeros(count, dtype=np.int16)
        for section in range(5):
            maximum = np.maximum(maximum, (sections == section).sum(axis=1))
        output["max_section_occupancy"] = maximum
    if "low_count" in wanted:
        output["low_count"] = (ordered <= 22).sum(axis=1)
    if "max_multiple_count" in wanted:
        maximum = np.zeros(count, dtype=np.int16)
        for divisor in range(3, 8):
            maximum = np.maximum(maximum, (ordered % divisor == 0).sum(axis=1))
        output["max_multiple_count"] = maximum
    if "max_arithmetic_length" in wanted:
        output["max_arithmetic_length"] = _arithmetic_lengths(ordered)
    if "geometric_triples" in wanted:
        total = np.zeros(count, dtype=np.int16)
        for a, b, c in _TRIPLE_INDICES:
            total += ordered[:, a] * ordered[:, c] == ordered[:, b] ** 2
        output["geometric_triples"] = total
    if wanted & DYNAMIC_FEATURES:
        previous, streaks = dynamic_context
        if "previous_overlap" in wanted:
            present = np.zeros(46, dtype=np.int8)
            present[list(previous)] = 1
            output["previous_overlap"] = present[ordered].sum(axis=1)
        if "max_streak_extension" in wanted:
            output["max_streak_extension"] = streaks[ordered].max(axis=1) + 1
    return {name: output[name] for name in selected}


def _history_rows(rows) -> list:
    """Normalize and sort history, rejecting ambiguous duplicate draw records."""
    parsed = []
    for row in rows:
        if not isinstance(row, Sequence) or len(row) != 3:
            raise ValueError("History rows must be (round, numbers, date) triples")
        round_num, numbers, _date = row
        if isinstance(round_num, (bool, np.bool_)) or not isinstance(round_num, (int, np.integer)) or round_num <= 0:
            raise ValueError("History round numbers must be positive integers")
        ticket = _as_combinations([numbers])[0]
        parsed.append((int(round_num), ticket))
    parsed.sort(key=lambda row: row[0])
    if any(a[0] == b[0] for a, b in zip(parsed, parsed[1:])):
        raise ValueError("Duplicate history round numbers")
    return parsed


def _advance_streaks(streaks, ticket) -> np.ndarray:
    updated = np.zeros(46, dtype=np.int64)
    updated[ticket] = streaks[ticket] + 1
    return updated


def history_features(rows, names=None) -> dict:
    """Compute history in ascending round order with no current/future context.

    First draws and first draws after gaps have previous_overlap=0 and
    max_streak_extension=1. These values indicate a reset, not evidence that a
    missing draw contained no matching numbers.
    """
    selected = _feature_names(names)
    parsed = _history_rows(rows)
    tickets = np.array([ticket for _, ticket in parsed], dtype=np.int16).reshape(-1, 6)
    static_names = tuple(name for name in selected if name not in DYNAMIC_FEATURES)
    output = compute_features(tickets, names=static_names)
    dynamic = set(selected) & DYNAMIC_FEATURES
    for name in dynamic:
        output[name] = np.empty(len(parsed), dtype=np.int64)
    if dynamic:
        streaks = np.zeros(46, dtype=np.int64)
        previous = ()
        last_round = None
        for idx, (round_num, ticket) in enumerate(parsed):
            if last_round is None or round_num != last_round + 1:
                streaks = np.zeros(46, dtype=np.int64)
                previous = ()
            if "previous_overlap" in dynamic:
                output["previous_overlap"][idx] = len(set(previous) & set(ticket))
            if "max_streak_extension" in dynamic:
                output["max_streak_extension"][idx] = int(streaks[ticket].max()) + 1
            streaks = _advance_streaks(streaks, ticket)
            previous, last_round = ticket, round_num
    return {name: output[name] for name in selected}


def latest_context(rows) -> dict:
    """Return context for predicting the draw after the latest observed round."""
    parsed = _history_rows(rows)
    streaks = np.zeros(46, dtype=np.int64)
    previous = ()
    last_round = None
    for round_num, ticket in parsed:
        if last_round is None or round_num != last_round + 1:
            streaks = np.zeros(46, dtype=np.int64)
        streaks = _advance_streaks(streaks, ticket)
        previous = tuple(int(n) for n in ticket)
        last_round = round_num
    return {"previous_numbers": previous, "streaks": streaks, "last_round": last_round}


def streak_continuation_report(rows) -> list:
    """Report conditional continuation, excluding final draws and missing gaps.

    Each opportunity is a number with current streak length k whose next draw is
    observed. A success means that same number occurs in that next draw. A 95%
    Wilson upper endpoint below 6/45 and at least 30 opportunities is a screening
    flag, not proof of a predictive advantage or a correction for repeated tests.
    """
    parsed = _history_rows(rows)
    opportunities = Counter()
    successes = Counter()
    streaks = np.zeros(46, dtype=np.int64)
    last_round = None
    for round_num, ticket in parsed:
        if last_round is not None and round_num == last_round + 1:
            present = set(int(n) for n in ticket)
            for number in np.flatnonzero(streaks):
                length = int(streaks[number])
                opportunities[length] += 1
                successes[length] += int(number in present)
        else:
            streaks = np.zeros(46, dtype=np.int64)
        streaks = _advance_streaks(streaks, ticket)
        last_round = round_num
    report = []
    z = 1.959963984540054
    for length, count in sorted(opportunities.items()):
        hits = successes[length]
        rate = hits / count
        z2n = z * z / count
        half_width = z * np.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count))
        upper = float((rate + z2n / 2 + half_width) / (1 + z2n))
        report.append(
            {
                "length": length,
                "opportunities": count,
                "successes": hits,
                "rate": rate,
                "wilson_upper": min(1.0, upper),
                "supported": count >= STREAK_MIN_OPPORTUNITIES and upper < STREAK_BASELINE,
            }
        )
    return report
