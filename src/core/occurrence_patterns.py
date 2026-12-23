"""Pattern values shared by chronological observations and candidate filtering.

No feature is evidence of prediction by itself. Values are measured identically
on draws and tickets; opportunity masks distinguish missing context from zero.
"""

import numpy as np

from src.core.extremeness_scorer import LOW, Tickets, bit_mask, count_bits
from src.core.historical_filter_features import (
    DYNAMIC_FEATURES,
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    MULTIPLES,
    STATIC_FORMULAS,
    _INT16_FEATURES,
    _as_combinations,
    _feature_names,
    _history_rows,
    measure,
    tens_sum,
    ticket_chunks,
)


STATIC_NAMES = tuple(name for name in FEATURE_NAMES if name not in DYNAMIC_FEATURES)
EXTRA_NAMES = (
    "min_gap",
    "gap_square_sum",
    "adjacent_pairs",
    "mirror_pairs",
    "square_count",
    "section15_max",
    "section10_distinct",
    "end_digit_sum",
    "middle_sum",
    "edge_sum",
    "multiple_3",
    "multiple_4",
    "multiple_5",
    "multiple_7",
    "residue3_max",
    "residue4_max",
    "section_1",
    "section_2",
    "section_3",
    "section_4",
    "section_5",
)
TEMPORAL_NAMES = ("previous_overlap", "lag2_overlap", "lag3_overlap", "recent5_overlap", "recent10_overlap")
NAMES = STATIC_NAMES + EXTRA_NAMES + TEMPORAL_NAMES + ("history_max_match",)
CATEGORICAL = frozenset(
    {
        "odd_count",
        "prime_count",
        "distinct_last_digits",
        "low_count",
        "max_same_last_digit",
        "max_section_occupancy",
        "max_consecutive",
        "max_multiple_count",
        "max_arithmetic_length",
        "geometric_triples",
        "ac_value",
        "adjacent_pairs",
        "mirror_pairs",
        "square_count",
        "section15_max",
        "section10_distinct",
        "multiple_3",
        "multiple_4",
        "multiple_5",
        "multiple_7",
        "residue3_max",
        "residue4_max",
        "section_1",
        "section_2",
        "section_3",
        "section_4",
        "section_5",
        *TEMPORAL_NAMES,
    }
)
REPEAT_NAMES = ("odd_count", "prime_count", "low_count", "max_consecutive", "section15_max", "section10_distinct")
DESCRIPTIONS = {
    **FEATURE_DESCRIPTIONS,
    "history_max_match": "현재 조합과 이전 모든 회차 중 최대 일치 개수 (현재/미래 회차 제외)",
    "min_gap": "정렬한 인접 번호의 최소 간격",
    "gap_square_sum": "인접 간격 제곱합",
    "adjacent_pairs": "차이가 1인 번호 쌍 수",
    "mirror_pairs": "합이 46인 번호 쌍 수",
    "square_count": "제곱수 번호 수",
    "section15_max": "1~15/16~30/31~45 구간 최대 점유 수",
    "section10_distinct": "다섯 색상 구간 중 사용한 구간 수",
    "end_digit_sum": "일의 자리 합",
    "middle_sum": "정렬한 가운데 두 번호 합",
    "edge_sum": "최소 번호와 최대 번호 합",
    "lag2_overlap": "2회 전 번호와 겹친 수",
    "lag3_overlap": "3회 전 번호와 겹친 수",
    "recent5_overlap": "직전 5회에 나온 번호의 합집합과 겹친 수",
    "recent10_overlap": "직전 10회에 나온 번호의 합집합과 겹친 수",
}
for _divisor in (3, 4, 5, 7):
    DESCRIPTIONS[f"multiple_{_divisor}"] = f"{_divisor}의 배수 개수"
for _modulus in (3, 4):
    DESCRIPTIONS[f"residue{_modulus}_max"] = f"{_modulus}으로 나눈 같은 나머지의 최대 점유 수"
for _section in range(1, 6):
    DESCRIPTIONS[f"section_{_section}"] = f"색상 구간 {_section}의 번호 개수"


def _mirror_pairs(tickets):
    """합이 46인 쌍의 수. 46 에서 뺀 번호의 비트와 겹치는 작은 쪽(22 이하)을 센다."""
    mirrored = 0
    for column in 46 - tickets.columns:
        mirrored = mirrored | 1 << column
    return tickets.count(LOW & mirrored)


SQUARES = bit_mask(lambda n: n in (1, 4, 9, 16, 25, 36))
SECTIONS_15 = [bit_mask(lambda n: (n - 1) // 15 == section) for section in range(3)]
RESIDUES = {divisor: [bit_mask(lambda n: n % divisor == rest) for rest in range(divisor)] for divisor in (3, 4)}
FORMULAS = {
    **{name: STATIC_FORMULAS[name] for name in STATIC_NAMES},
    "min_gap": lambda t: t.gaps.min(axis=0),
    "gap_square_sum": lambda t: (t.gaps * t.gaps).sum(axis=0),
    "adjacent_pairs": lambda t: count_bits(t.bits & t.bits >> 1),
    "mirror_pairs": _mirror_pairs,
    "square_count": lambda t: t.count(SQUARES),
    "section15_max": lambda t: t.most(SECTIONS_15),
    "section10_distinct": lambda t: (t.sections > 0).sum(axis=0, dtype=np.uint8),
    "end_digit_sum": lambda t: t.total - 10 * tens_sum(t),
    "middle_sum": lambda t: t.numbers[2] + t.numbers[3],
    "edge_sum": lambda t: t.numbers[0] + t.numbers[5],
    **{f"multiple_{divisor}": lambda t, mask=MULTIPLES[divisor]: t.count(mask) for divisor in (3, 4, 5, 7)},
    **{f"residue{divisor}_max": lambda t, masks=masks: t.most(masks) for divisor, masks in RESIDUES.items()},
    **{f"section_{number}": lambda t, number=number: t.sections[number - 1] for number in range(1, 6)},
}
_INT16_NAMES = _INT16_FEATURES | {"min_gap", "middle_sum", "edge_sum"}


def static_values(tickets, names=None):
    """Compute only requested static features, also for empty candidate chunks."""
    tickets = _as_combinations(tickets)
    names = tuple(FORMULAS if names is None else names)
    unknown = set(names) - set(FORMULAS)
    if unknown:
        raise ValueError(f"Unknown static features: {sorted(unknown)}")
    _feature_names(name for name in names if name in STATIC_NAMES)
    if not len(tickets):
        return {name: np.empty(0, dtype=np.int16) for name in names}
    return measure(tickets, {name: FORMULAS[name] for name in names}, _INT16_NAMES)


def never_seen(tickets, history, values=None):
    """역대 당첨번호(history)에 한 번도 없던 모습의 조합이면 True.

    개수처럼 끊어지는 값은 나온 적 없는 값일 때, 합계처럼 이어지는 값은 역대 최솟값과 최댓값을
    벗어날 때 해당한다. 과거 1등과 여섯 개가 모두 같은 조합도 나온 적이 없으므로 포함한다.
    values 는 tickets 의 static_values 를 이미 구했을 때 넘겨 다시 계산하지 않게 한다.
    """
    tickets, history = _as_combinations(tickets), _as_combinations(history)
    if not len(history):
        raise ValueError("Never-seen patterns need winning history")
    limits = {}
    for name, past in static_values(history).items():
        low, high = int(past.min()), int(past.max())
        # 끊어지는 값은 최솟값과 최댓값 사이에서 빠진 값도 나온 적 없는 값이다.
        limits[name] = low, high, set(range(low, high)) - set(past.tolist()) if name in CATEGORICAL else ()
    # 과거 1등과 같은지는 번호 비트를 소수로 나눈 나머지의 표로 먼저 거르고, 남은 2% 만 정확히 견준다.
    winners, shortlist = Tickets(history).bits, np.zeros(65_521, dtype=bool)
    shortlist[winners % len(shortlist)] = True
    blocked, similar = np.empty((2, len(tickets)), dtype=bool)
    for part, chunk in ticket_chunks(tickets):
        similar[part] = shortlist[chunk.bits % len(shortlist)]
        found = np.zeros(len(chunk.bits), dtype=bool)
        for name, (low, high, missing) in limits.items():
            value = FORMULAS[name](chunk) if values is None else values[name][part]
            found |= (value < low) | (value > high)
            for number in missing:
                found |= value == number
        blocked[part] = found
    similar = np.flatnonzero(similar)
    blocked[similar] |= np.isin(Tickets(tickets[similar]).bits, winners)
    return blocked


def history_values(rows):
    """Return arrays and known-context masks; labels never enter their own context."""
    from src.core.historical_match import analyze_historical_matches

    parsed = _history_rows(rows)
    tickets = np.asarray([ticket for _, ticket in parsed], dtype=np.int16).reshape(-1, 6)
    output = static_values(tickets)
    known = {name: np.ones(len(rows), dtype=bool) for name in output}
    # Dynamic contexts reset at missing draws instead of treating a missing draw as absence.
    for name in TEMPORAL_NAMES:
        output[name] = np.zeros(len(rows), dtype=np.int16)
        known[name] = np.zeros(len(rows), dtype=bool)
    segment = []
    for index, (round_num, ticket) in enumerate(parsed):
        if index and round_num != parsed[index - 1][0] + 1:
            segment = []
        for name, lag, width in temporal_definitions():
            if len(segment) >= lag:
                prior = segment[-lag] if width == 1 else np.unique(np.asarray(segment[-width:]))
                output[name][index] = np.isin(ticket, prior).sum()
                known[name][index] = True
        segment.append(ticket)
    analysis = analyze_historical_matches(tickets, round_ids=[r for r, _ in parsed])
    output["history_max_match"] = np.asarray(analysis.max_matches)
    known["history_max_match"] = output["history_max_match"] >= 0
    return parsed, output, known


def temporal_definitions():
    return (
        ("previous_overlap", 1, 1),
        ("lag2_overlap", 2, 1),
        ("lag3_overlap", 3, 1),
        ("recent5_overlap", 5, 5),
        ("recent10_overlap", 10, 10),
    )


def context_values(tickets, history, names, match_index=None):
    """Candidate features and availability using only the supplied prior draws."""
    tickets = _as_combinations(tickets)
    names = set(names)
    output = static_values(tickets, sorted(names - set(TEMPORAL_NAMES) - {"history_max_match"}))
    known = {name: True for name in output}
    segment = []
    for i, (round_num, ticket) in enumerate(history):
        if i and round_num != history[i - 1][0] + 1:
            segment = []
        segment.append(ticket)
    for name, lag, width in temporal_definitions():
        if name not in names:
            continue
        known[name] = len(segment) >= lag
        prior = (segment[-lag] if width == 1 else np.unique(np.asarray(segment[-width:]))) if known[name] else []
        output[name] = np.isin(tickets, prior).sum(axis=1)
    if "history_max_match" in names:
        from src.core.historical_match import HistoricalMatchIndex

        if match_index is None:
            match_index = HistoricalMatchIndex([ticket for _, ticket in history])
        output["history_max_match"] = match_index.maximum_matches(tickets, minimum=3)
        known["history_max_match"] = bool(history)
    return output, known


def repeat_opportunities(values, rounds, value, length):
    """Before-draw opportunity: exactly length consecutive earlier equal values."""
    opportunity = np.zeros(len(values), dtype=bool)
    run = 0
    for i in range(len(values)):
        if i and rounds[i] != rounds[i - 1] + 1:
            run = 0
        opportunity[i] = run == length
        run = run + 1 if values[i] == value else 0
    return opportunity


def repeat_active(history, feature, value, length):
    if not history:
        return False
    # At most length+1 earlier observations determine an EXACT run length.
    tail = history[slice(-(length + 1), None)]
    values = static_values(np.asarray([ticket for _, ticket in tail]), [feature])[feature]
    run = 0
    for i in range(len(tail) - 1, -1, -1):
        if values[i] != value or (i < len(tail) - 1 and tail[i + 1][0] != tail[i][0] + 1):
            break
        run += 1
    return run == length


def clause_mask(values, clause):
    data = values[clause["feature"]]
    op, threshold = clause["op"], clause["threshold"]
    if op == "eq":
        return data == threshold
    if op == "le":
        return data <= threshold
    if op == "ge":
        return data >= threshold
    raise ValueError(f"Unknown occurrence comparison: {op}")
