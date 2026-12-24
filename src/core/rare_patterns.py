"""모습마다 선을 따로 그어, 역대 1등에서 나오지 않은 값을 가진 조합을 지운다. 후보를 만드는 기본 방식이다.

모습은 124가지다. 조합의 생김새 95가지, 지난 회차로 정한 번호 묶음에서 몇 개가 들었나 25가지, 지난 1등과 몇 개까지 같은가 4가지.
모습마다 양 끝에서 한 칸씩 들어오며 센다. 예: 지난 1등과 6개 같음 0번, 5개 이상 21번, 4개 이상 635번.

선은 그 모습의 지난 1등이 정하므로 모습마다 다르고, 새 회차가 들어올 때마다 다시 긋는다. 얼마나 세게 지울지는 세기 N 으로 정한다.
- 그 모습에서 가장 흔한 값의 2N분의 1보다 드문 값은 늘 지운다.
- 2N분의 1 ~ N분의 1 은 그 모습의 기록이 정한다. 거기까지 지웠을 때 놓친 1등이 같은 양을 고르게 지웠을 때보다 많으면 지우지 않는다.
- N분의 1보다 흔한 값은 남긴다.
세기는 되돌려 시험이 정한다. 최근 750회에서 그 앞 기록만으로 선을 그었을 때, 지워진 실제 1등이 LOSS 를 넉넉히 밑도는 세기 가운데
가장 많이 지우는 것을 쓴다. 지금 뽑히는 것은 NEVER, 곧 1등이 한 번도 나오지 않은 값만 지우는 세기다. 이때 지난 1등은 하나도 지워지지 않는다.

이미 1등이었던 조합은 '지난 1등과 6개 같음'이 0번이라 저절로 빠진다. 견준 방법과 성적은 docs/RARE_PATTERNS.md 에 있다.
"""

from functools import lru_cache
import hashlib
import json
import logging
import os

import numpy as np

from src.core import fast
from src.core.extremeness_scorer import ExtremenessScorer, Tickets, bit_mask, count_bits
from src.core.historical_filter_features import ticket_chunks
from src.core.occurrence_patterns import FORMULAS
from src.core.stage_rules import FIRST, SETS, STATIC, TOTAL, WINDOWS, history_of, label, load_counts, near_count

NAMES = (*STATIC, *SETS, *WINDOWS)
# 선의 세기 N: 그 모습에서 가장 흔한 값의 N분의 1 까지를 드문 값으로 본다. 뒤로 갈수록 많이 지운다.
NEVER = 10_000  # 회차가 이보다 적으므로 한 번이라도 나온 값은 모두 남는다.
LIMITS = (NEVER, 500, 200, 100, 50, 30, 20, 10, 5)
# 되돌려 시험에서 지워져도 되는 1등의 몫. 많이 지우는 만큼 1등도 함께 지워졌다(우리 750회에서 80%를 지우면 78%, 다른 나라 41,386회도 같다).
LOSS = 0.05
LEAST = 100  # 이만큼의 회차를 세지 못한 모습에는 선을 긋지 않는다.
FOLDS, WINDOW, SAMPLE = 15, 50, 50_000  # 되돌려 시험: 최근 750회를 50회씩 나눠 그 앞 기록만으로 선을 긋는다.
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "rare_patterns.json")
_SIZE = 1700  # 생김새 값의 끝. 가장 큰 값은 간격 제곱합의 1,604 다.
# 값이 25가지를 넘는 모습. 가장 흔한 값도 몇 % 뿐이라, 양 끝에서 세어 만나는 절반을 가장 흔한 것으로 친다.
WIDE = frozenset(
    "sum max_gap range std_x10 digit_sum gap_square_sum end_digit_sum middle_sum edge_sum low_three_sum high_three_sum".split()
)

# ---------------------------------------------------------------- 생김새 95가지를 비트로 빨리 재는 식. t 는 조합 한 묶음(Tickets)
_ROWS = [bit_mask(lambda n: (n - 1) // 7 == row) for row in range(7)]
_COLUMNS = [bit_mask(lambda n: (n - 1) % 7 == column) for column in range(7)]
_BORDER = _ROWS[0] | _ROWS[6] | _COLUMNS[0] | _COLUMNS[6]
_QUARTERS = [bit_mask(lambda n: low <= n <= high) for low, high in ((1, 11), (12, 22), (23, 33), (34, 45))]
_MIRRORED = [1 << a | 1 << b for a, b in ((12, 21), (13, 31), (14, 41), (23, 32), (24, 42), (34, 43))]
_DIGIT_SUM = np.array([n // 10 + n % 10 for n in range(46)], np.int8)
_MULTIPLES = [(1 << a, bit_mask(lambda n: n > a and n % a == 0)) for a in range(1, 23)]
_POWERS = {  # 앞 수에 같은 수를 곱해 가는 번호들. 길이마다의 비트
    size: [
        sum(1 << first * ratio**power for power in range(size))
        for first in range(1, 46)
        for ratio in range(2, 46)
        if first * ratio ** (size - 1) <= 45
    ]
    for size in range(3, 7)
}


def _longest_run(digits):
    best = run = 0
    for digit in range(10):
        run = run + 1 if digits >> digit & 1 else 0
        best = max(best, run)
    return best


_DIGIT_RUN = np.array([_longest_run(digits) for digits in range(1024)], np.uint8)


def _digits(t):
    """든 끝수의 비트."""
    bits = t.bits
    for tens in (40, 20, 10):
        bits = bits | bits >> tens
    return bits & 1023


def _used(t, masks):
    return sum((t.bits & mask != 0).view(np.uint8) for mask in masks)


def _step(t, gap):
    """번호가 gap 만큼씩 이어지는 최장 길이."""
    joined, length = t.bits & t.bits >> gap, 1
    for times in range(2, 45 // gap + 2):
        found = joined != 0
        length = length + found.view(np.uint8)
        if times * gap > 44 or not found.any():
            break
        joined = joined & t.bits >> times * gap
    return length


def _outliers(t):
    n = t.numbers
    low, high = n[1] + 0.25 * (n[2] - n[1]), n[3] + 0.75 * (n[4] - n[3])
    width = high - low
    return ((n < low - width) | (n > high + width)).sum(axis=0)


def _powers(t):
    """곱해 가는 번호의 최장 개수. 배수인 짝이 없으면 0, 있으면 2 이상."""
    out = np.zeros(len(t.bits), np.uint8)
    for number, multiples in _MULTIPLES:
        out[(t.bits & number != 0) & (t.bits & multiples != 0)] = 2
    for size, masks in _POWERS.items():
        for mask in masks:
            out[t.bits & mask == mask] = size
    return out


def _gap_kinds(t):
    return count_bits(np.bitwise_or.reduce(1 << t.gaps.astype(np.int64), axis=0))


VALUES = {
    **FORMULAS,
    **{f"legacy_fixed_step_{gap}": lambda t, gap=gap: _step(t, gap) for gap in range(2, 45)},
    "legacy_digit_sum_range": lambda t: np.ptp(_DIGIT_SUM[t.columns], axis=0),
    "legacy_outlier_count": _outliers,
    "legacy_quadrant_max": lambda t: t.most(_QUARTERS),
    "legacy_geometric_max": _powers,
    "paper_row_max": lambda t: t.most(_ROWS),
    "paper_column_max": lambda t: t.most(_COLUMNS),
    "paper_rows": lambda t: _used(t, _ROWS),
    "paper_columns": lambda t: _used(t, _COLUMNS),
    "paper_border": lambda t: t.count(_BORDER),
    "parity_turns": lambda t: ((t.columns[1:] ^ t.columns[:-1]) & 1).sum(axis=0),
    "gap_kinds": _gap_kinds,
    "digit_run": lambda t: _DIGIT_RUN[_digits(t)],
    "low_three_sum": lambda t: t.numbers[:3].sum(axis=0),
    "high_three_sum": lambda t: t.numbers[3:].sum(axis=0),
    "mirrored_pairs": lambda t: sum((t.bits & pair == pair).view(np.uint8) for pair in _MIRRORED),
}
# 95가지를 다 재기 전에 거르는 차례. 짧은 시간에 많이 지우는 모습부터 재면 814만 개가 41%, 19% 로 줄어든다.
_SIEVES = (
    ("section_1", "section_2", "section_3", "section_4", "section_5", "edge_sum", "middle_sum", "range", "low_three_sum",
     "high_three_sum", "paper_border", "min_gap", "gap_square_sum", "std_x10", "multiple_4", "multiple_7", "square_count",
     "legacy_fixed_step_42", "legacy_fixed_step_43", "legacy_digit_sum_range", "end_digit_sum", "digit_sum"),
    ("residue3_max", "distinct_last_digits", "digit_run", "max_consecutive", "parity_turns", "ac_value", "legacy_outlier_count",
     *(f"legacy_fixed_step_{gap}" for gap in range(3, 20))),
)


# ---------------------------------------------------------------- 모습마다의 선
@lru_cache(maxsize=1)
def _shapes():
    """생김새마다 (값, 그 값을 가진 조합의 비율). 회차와 상관없는 고정 값이다."""
    rows = {name: sorted((int(value), count) for value, count in counts.items()) for name, counts in load_counts().items()}
    return {name: tuple(np.array(rows[name]).T / [[1], [TOTAL]]) for name in STATIC}


def _record(history, t, name):
    """앞 t 회의 기록에서 한 모습의 (값, 값마다 1등 수, 고르게 나왔다면의 수, 지금 그 값을 가진 조합의 비율, 센 회차 수)"""
    if name in STATIC:
        values, share = _shapes()[name]
        values = values.astype(np.int64)
        return values, np.bincount(history.shape[name][:t], minlength=_SIZE)[values], share * t, share, t
    # 지난 회차로 정하는 모습은 이력이 쌓인 101회부터 센다. 모든 1등과의 비교는 2회부터 센다.
    start, j = 1 if name == "match_all" else FIRST - 1, NAMES.index(name) - len(STATIC)
    values = np.arange(3 if name in WINDOWS else 0, 7)
    count = np.bincount(history.past[start:t, j], minlength=7)[values]
    return values, count, history.share[start:t, j].sum(axis=0)[values], history.share[t, j][values], max(t - start, 0)


def _most(name, record):
    """그 모습에서 가장 흔한 값이 나온 수"""
    return record[4] / 2 if name in WIDE else record[1].max()


def _edges(name, record, limits):
    """세기마다 지우는 두 끝: (이 값 이하, 이 값 이상). 지울 것이 없으면 값의 바깥이다."""
    values, count, even, _, rounds = record
    limits, most, edges = np.asarray(limits)[:, None], _most(name, record), []
    for outside, order in ((values[0] - 1, slice(None, -1)), (values[-1] + 1, slice(None, 0, -1))):
        missed, fair = count[order].cumsum(), even[order].cumsum()
        gone = (missed * 2 * limits < most) | (missed * limits < most) & (missed <= fair)
        deepest = np.where(gone, np.arange(1, gone.shape[1] + 1), 0).max(axis=1)
        edges.append(np.append(outside, values[order])[deepest if rounds >= LEAST else 0 * deepest])
    return edges


class Lines:
    """당첨 기록 draws (R, 6), bonus (R,) 로 모습마다 그은 선. 다음 회차의 후보를 만들 때 쓴다.

    low, high: {모습: 이 값 이하, 이 값 이상을 지운다}
    table: {모습: 값마다 얼마나 흔한가}. 그 값부터 가까운 끝까지의 1등 수를 가장 흔한 값과 견준 것이다(많아야 1). 지우는 값은 0 이다.
    """

    def __init__(self, draws, bonus, limit=NEVER):
        rounds, history = len(draws), history_of(draws, bonus)
        self.limit, self.rounds, self.draws, self.sets = limit, rounds, history.draws[:rounds], history.sets[rounds]
        self.records = {name: _record(history, rounds, name) for name in NAMES}
        self.low, self.high, self.table = {}, {}, {}
        for name, record in self.records.items():
            values, count = record[:2]
            self.low[name], self.high[name] = (int(edge[0]) for edge in _edges(name, record, [limit]))
            near = np.minimum(count.cumsum(), count[::-1].cumsum()[::-1]) / max(_most(name, record), 1)
            kept = (values > self.low[name]) & (values < self.high[name])
            self.table[name] = np.zeros(_SIZE if name in STATIC else 7, np.float32)
            self.table[name][values] = np.where(kept, np.minimum(near, 1) if record[4] >= LEAST else 1, 0)


# ---------------------------------------------------------------- 지우기
def rarest(tickets, lines):
    """조합마다 가장 드문 모습이 얼마나 흔한가(그 모습에서 가장 흔한 값이 1). 지우는 값이 하나라도 있으면 0 이다."""
    tickets, table = np.asarray(tickets), lines.table
    left = np.arange(len(tickets))
    for names in _SIEVES:
        # 남기는 값의 양 끝만 견준다. 나머지는 마지막에 124가지를 다시 재며 거른다.
        ends = {name: np.flatnonzero(table[name]) for name in names}
        ends = {name: (common[0], common[-1]) for name, common in ends.items() if len(common)}
        keep = np.empty(len(left), bool)
        for part, chunk in ticket_chunks(tickets[left]):
            outside = np.zeros(len(chunk.bits), bool)
            for name, (low, high) in ends.items():
                value = VALUES[name](chunk)
                outside |= (value < low) | (value > high)
            keep[part] = ~outside
        left = left[keep]
    share = np.ones(len(left), np.float32)
    for part, chunk in ticket_chunks(tickets[left]):
        for name in STATIC:
            np.minimum(share[part], table[name][np.asarray(VALUES[name](chunk)).astype(np.intp)], out=share[part])
        for name, chosen in zip(SETS, lines.sets):
            np.minimum(share[part], table[name][count_bits(chunk.bits & chosen)], out=share[part])
    left, share = left[share > 0], share[share > 0]
    for name, (_, width) in WINDOWS.items():
        np.minimum(share, table[name][near_count(tickets[left], lines.draws, width)], out=share)
    out = np.zeros(len(tickets), np.float32)
    out[left] = share
    return out


def common(lines):
    """814만 조합 가운데 지우는 값이 하나도 없는 것 (K, 6) 과, 저마다의 rarest 값. 사전순이다."""
    if fast.native:
        table, widths = lines.table, [width for _, width in WINDOWS.values()]
        shape, inside, near = (np.stack([table[name] for name in names]) for names in (STATIC, SETS, WINDOWS))
        won = lines.draws.astype(np.int8)
        return fast.native.keep_common(shape, lines.sets.tolist(), inside, won, widths, near, fast.THREADS)
    tickets = ExtremenessScorer.all_combinations()
    share = rarest(tickets, lines)
    kept = np.flatnonzero(share)
    return tickets[kept], share[kept]


# ---------------------------------------------------------------- 화면과 기록
def _cuts(name, lines):
    """한 모습에서 지우는 끝마다 (글, 그 값이었던 1등 수, 고르게 나왔다면의 수, 그 값을 가진 조합 수). 그런 조합이 없는 끝은 뺀다."""
    values, count, even, share, _ = lines.records[name]
    out = []
    for word, gone in (("이하", values <= lines.low[name]), ("이상", values >= lines.high[name])):
        if share[gone].sum() > 0:
            edge = values[gone][-1 if word == "이하" else 0]
            text = f"{edge}" if (share[gone] > 0).sum() == 1 and share[values == edge] > 0 else f"{edge} {word}"
            out.append((text, int(count[gone].sum()), float(even[gone].sum()), round(share[gone].sum() * TOTAL)))
    return out


def describe(lines, before=None):
    """모습마다의 선을 지운 조합이 많은 차례로:
    [{name, label, rounds(센 회차), cuts: [{text, wins, fair, total}], rows: [{value, wins, total, gone}], before}]
    rows 는 값마다의 1등 수와 조합 수다. 값이 많은 모습은 지우는 끝과 그 사이만 적는다. before 는 지난 회차까지의 선과 다를 때 그 선의 글이다.
    """
    out = []
    for name in NAMES:
        values, count, _, share, rounds = lines.records[name]
        low, high, cuts = lines.low[name], lines.high[name], _cuts(name, lines)
        kept = (values > low) & (values < high) & (share > 0)
        if name in WIDE:
            middle = values[kept]
            rows = [{"value": text, "wins": wins, "total": total, "gone": True} for text, wins, _, total in cuts]
            rows.insert(int(low >= values[0]), {"value": f"{middle[0]}~{middle[-1]}", "wins": int(count[kept].sum()),
                                                "total": round(share[kept].sum() * TOTAL), "gone": False})
        else:
            rows = [{"value": f"{value}{' 이하' if name in WINDOWS and value == 3 else ''}", "wins": int(wins),
                     "total": round(part * TOTAL), "gone": not low < value < high}
                    for value, wins, part in zip(values.tolist(), count, share) if part > 0]
        moved = before and (before.low[name], before.high[name]) != (low, high)
        out.append({
            "name": name, "label": label(name), "rounds": int(rounds), "rows": rows,
            "cuts": [dict(zip(("text", "wins", "fair", "total"), cut)) for cut in cuts],
            "before": [cut[0] for cut in _cuts(name, before)] if moved else None,
        })
    return sorted(out, key=lambda row: -sum(cut["total"] for cut in row["cuts"]))


def reasons(ticket, lines):
    """이 조합의 모습 124가지를 드문 차례로: [{label, value, wins(그 값부터 끝까지였던 1등 수), rounds, gone}]"""
    chunk, out = Tickets(np.asarray([sorted(ticket)])), []
    for name in NAMES:
        if name in STATIC:
            value = VALUES[name](chunk)
        elif name in SETS:
            value = count_bits(chunk.bits & lines.sets[list(SETS).index(name)])
        else:
            value = near_count(np.asarray([sorted(ticket)]), lines.draws, WINDOWS[name][1])
        value = int(np.asarray(value).reshape(-1)[0])
        values, count, _, _, rounds = lines.records[name]
        side = min((count[values <= value].sum(), "이하", values[0]), (count[values >= value].sum(), "이상", values[-1]))
        out.append((float(lines.table[name][value]), side[0] / max(rounds, 1), {
            "label": label(name), "value": f"{value}" if value == side[2] else f"{value} {side[1]}",
            "wins": int(side[0]), "rounds": int(rounds), "gone": bool(lines.table[name][value] == 0)}))
    return [row for _, _, row in sorted(out, key=lambda found: found[:2])]


# ---------------------------------------------------------------- 세기를 매주 되돌려 시험해 정하기
def compare_limits(draws, bonus, folds=FOLDS, window=WINDOW, size=SAMPLE):
    """세기마다 [{limit, ratio(남기는 비율), hits(남은 실제 1등), expected(고르게 지웠다면 남았을 1등)}].

    구간마다 그 앞 기록만으로 선을 긋는다. 번호 묶음과 지난 1등은 회차마다 바뀌므로 1등은 그 회차의 것으로 재고,
    남기는 비율은 고르게 뽑은 조합 size 개로 구간이 시작할 때 잰다.
    """
    total = len(draws)
    start = total - folds * window
    if start < FIRST - 1 + LEAST:
        raise ValueError(f"세기를 견주려면 {FIRST - 1 + LEAST + folds * window}회 이상의 당첨 기록이 필요합니다")
    history = history_of(draws, bonus)
    winners = np.column_stack([*(history.shape[name][:total] for name in STATIC), history.past[:total]])
    tickets = Tickets(np.sort(np.random.default_rng(0).random((size, 45)).argsort(axis=1)[:, :6] + 1, axis=1))
    shape = np.column_stack([np.asarray(VALUES[name](tickets)).astype(np.int16) for name in STATIC])
    won = Tickets(history.draws[:total]).bits
    every = np.zeros(size, np.uint8)
    for first in range(0, start, 100):
        every = np.maximum(every, count_bits(tickets.bits[:, None] & won[first : min(first + 100, start)]).max(axis=1))
    kept, hits = np.zeros((2, len(LIMITS)))
    for first in range(start, total, window):
        same = count_bits(tickets.bits[:, None] & won[max(first - 200, 0) : first])
        every = np.maximum(every, same.max(axis=1))
        near = [every if not width else same[:, -width:].max(axis=1) for _, width in WINDOWS.values()]
        inside = count_bits(tickets.bits[:, None] & history.sets[first])
        sample = np.column_stack([shape, inside, np.maximum(np.column_stack(near), 3)]).astype(np.int16)
        edges = np.array([_edges(name, _record(history, first, name), LIMITS) for name in NAMES], np.int16)
        for i in range(len(LIMITS)):
            low, high = edges[:, 0, i], edges[:, 1, i]
            kept[i] += 1 - ((sample <= low) | (sample >= high)).any(axis=1).mean()
            now = winners[first : first + window]
            hits[i] += np.count_nonzero(~((now <= low) | (now >= high)).any(axis=1))
    return [
        {"limit": limit, "ratio": float(ratio / folds), "hits": int(hit), "expected": float(ratio * window)}
        for limit, ratio, hit in zip(LIMITS, kept, hits)
    ]


def choose_limit(rows, total=FOLDS * WINDOW):
    """지워진 실제 1등이 LOSS 보다 우연의 폭(수의 제곱근)만큼 적은 세기 가운데 가장 많이 지우는 것. 없으면 한 번도 안 나온 값만 지운다.

    한도에 간신히 드는 세기는 다음 1등을 한도보다 많이 지우기 쉽다. 950~1254회 305주를 되풀이하니 여유가 없으면 19번(6.2%),
    있으면 12번(3.9%) 지웠다. 다른 나라 여섯 줄기 5,161주에서는 180번과 167번이었다."""
    lost = [(row["limit"], total - row["hits"]) for row in rows]
    return min((limit for limit, n in lost if n + n**0.5 <= LOSS * total), default=NEVER)


def load(path=PATH):
    """저장된 견주기 결과. 없거나 깨졌으면 None."""
    try:
        with open(path, encoding="utf-8") as f:
            result = json.load(f)
        if type(result["round"]) is int and all(limit in LIMITS for limit in result["used"].values()):
            return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def limit_at(round_number, path=PATH):
    """round_number 회까지의 기록으로 후보를 만들 때 쓰는 세기. 그때까지 마지막으로 정한 것이다."""
    used = (load(path) or {"used": {}})["used"]
    known = [int(r) for r in used if int(r) <= round_number]
    return used[str(max(known))] if known else NEVER


def refresh(db_manager, path=PATH):
    """새 회차가 들어왔으면 세기들을 다시 되돌려 시험해, 다음 후보에 쓸 세기를 정한다.

    모습마다의 선은 여기서 저장하지 않는다. 후보를 만들 때마다 그때까지의 기록으로 새로 긋는다."""
    records = sorted((int(r), n) for r, n in db_manager.get_numbers_with_bonus())
    latest, before = records[-1][0], load(path)
    numbers = np.array([n for _, n in records], np.int64)
    # 같은 회차의 번호를 고쳐 적거나, 지워진 1등의 한도(LOSS), 견줄 세기, 고르는 법(choose_limit)을 바꾸면 그 자리에서 다시 고른다.
    history = hashlib.sha256(numbers.tobytes() + repr((LOSS, LIMITS, "제곱근만큼 여유")).encode()).hexdigest()[:16]
    if before and before.get("history") == history:
        return before
    if [r for r, _ in records] != list(range(1, latest + 1)):
        raise ValueError("당첨 기록에 빠진 회차가 있어 모습마다의 선을 그을 수 없습니다")
    rows = compare_limits(numbers[:, :6], numbers[:, 6])
    chosen = choose_limit(rows)
    now = next(row for row in rows if row["limit"] == chosen)
    result = {
        "round": latest,
        "history": history,
        "rounds": FOLDS * WINDOW,
        "window": WINDOW,
        "rows": rows,
        "used": {**(before["used"] if before else {}), str(latest): chosen},
    }
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    os.replace(temporary, path)
    logging.getLogger(__name__).info(
        f"[드문 모습] 세기 {len(rows)}가지를 최근 {FOLDS * WINDOW}회에 되돌려 시험함. 고른 세기: "
        + ("1등이 한 번도 안 나온 값만" if chosen == NEVER else f"가장 흔한 값의 {chosen}분의 1까지")
        + f"(조합 {1 - now['ratio']:.1%} 를 지우고, 실제 1등은 {FOLDS * WINDOW - now['hits']}번 지워짐)"
    )
    return result
