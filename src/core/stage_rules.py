"""제외 기준을 단계마다 매주 다시 시험하고, 통과한 단계만 제외 기준에 넣는다.

단계는 '값이 k 이상(또는 이하)인 조합을 지운다'는 규칙 하나다. 예: 과거 1등과 6개 일치 -> 5개 이상 -> 4개 이상.
회차마다 그 앞 회차만 보고 지웠을 때 1등이 지워진 횟수를, 같은 양을 고르게 지웠을 때의 기대와 견준다.
기대는 표본이 아니라 814만 조합에서 정확히 센 비율이다.

수천 단계를 함께 시험하면 우연히 좋아 보이는 단계가 늘 나온다. 2026-12-23 전수 시험에서 단계 3만 2천 개의
앞 400회 성적과 뒤 350회 성적은 상관이 0 이었고, 앞 성적으로 고른 방법은 뒤에서 지금 방식보다 못했다
(docs/STAGE_TESTS.md). 그래서 한 번 시험할 때 모든 단계 가운데 하나라도 우연히 통과할 가능성이 CHANCE 를 넘지 않게 문턱을 잡는다.
통과한 단계는 다음 후보부터 자동으로 빠지고, 새 회차로 성적이 나빠지면 다음 주에 자동으로 되돌아온다.
"""

import hashlib
import json
import logging
from math import comb
import os

import numpy as np

from src.core.legacy_occurrence_patterns import legacy_pattern_values
from src.core.occurrence_patterns import EXTRA_NAMES, STATIC_NAMES, static_values
from src.core.pattern_ledger import _KEEP4, _KEEP5, _PAIRS39, _rank, label as ledger_label

TOTAL = comb(45, 6)
FIRST = 101  # 이 회차부터 채점한다. 그 앞은 이력을 쌓는 기간이다.
RECENT = 300  # 최근 성적을 따로 보일 회차 수
CHANCE = 0.05
# 여기 있는 단계는 2026-12 전수 시험(서로 다른 단계 32,289개)의 결과를 본 뒤에 고른 것이다. 지금 재는 단계 수로만 나누면
# 이미 좋아 보여서 들어온 단계가 쉽게 통과하므로 그때 본 수로 나눈다.
TESTED = 32_289
LEAST, MOST = 0.001, 0.9  # 지우는 비율이 이 사이인 단계만 시험한다(1등과의 일치는 6개부터 모두 본다).
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(_ROOT, "data", "stage_rules.json")
COUNTS_PATH = os.path.join(_ROOT, "configs", "stage_value_counts.json")

# ---------------------------------------------------------------- 모양: 조합만 보면 정해지는 값
_NUMBER = np.arange(46)
_ROW, _COLUMN = (_NUMBER - 1) // 7, (_NUMBER - 1) % 7  # 용지는 한 줄에 7칸이고 마지막 줄은 43~45 다.
_BORDER = (_ROW == 0) | (_ROW == 6) | (_COLUMN == 0) | (_COLUMN == 6)
_MIRROR = {(a, b) for a in range(1, 46) for b in range(a + 1, 46) if a >= 10 and b == a % 10 * 10 + a // 10}


def _most(groups, size):
    return np.max([(groups == g).sum(1) for g in range(size)], axis=0)


def _kinds(groups, size):
    return sum((groups == g).any(1) for g in range(size))


def _digit_run(tickets):
    """이어지는 끝수의 최장 길이. 예: 11, 22, 33 은 끝수 1, 2, 3 이라 3 이다."""
    has = np.stack([(tickets % 10 == d).any(1) for d in range(10)], 1)
    best = run = np.zeros(len(tickets), np.int64)
    for d in range(10):
        run = (run + 1) * has[:, d]
        best = np.maximum(best, run)
    return best


def _mirrored(tickets):
    return sum(np.isin(tickets, (a,)).any(1) & np.isin(tickets, (b,)).any(1) for a, b in sorted(_MIRROR)) + 0


_NEW = {
    "paper_row_max": ("용지 같은 줄에 몰린 번호", lambda t: _most(_ROW[t], 7)),
    "paper_column_max": ("용지 같은 칸(세로)에 몰린 번호", lambda t: _most(_COLUMN[t], 7)),
    "paper_rows": ("번호가 든 용지 줄 수", lambda t: _kinds(_ROW[t], 7)),
    "paper_columns": ("번호가 든 용지 칸(세로) 수", lambda t: _kinds(_COLUMN[t], 7)),
    "paper_border": ("용지 테두리에 있는 번호", lambda t: _BORDER[t].sum(1)),
    "parity_turns": ("순서대로 볼 때 홀짝이 바뀐 횟수", lambda t: (np.diff(t % 2, axis=1) != 0).sum(1)),
    "gap_kinds": ("서로 다른 간격의 종류", lambda t: 1 + (np.diff(np.sort(np.diff(t, axis=1), 1), axis=1) != 0).sum(1)),
    "digit_run": ("이어지는 끝수의 길이", _digit_run),
    "low_three_sum": ("작은 세 번호의 합", lambda t: t[:, :3].sum(1)),
    "high_three_sum": ("큰 세 번호의 합", lambda t: t[:, 3:].sum(1)),
    "mirrored_pairs": ("앞뒤를 뒤집은 짝(12와 21)", _mirrored),
}
# 옛 필터 가운데 위 목록과 겹치지 않는 것만 쓴다.
_LEGACY = tuple(f"legacy_fixed_step_{step}" for step in range(2, 45)) + (
    "legacy_digit_sum_range",
    "legacy_outlier_count",
    "legacy_quadrant_max",
    "legacy_geometric_max",
)
STATIC = STATIC_NAMES + EXTRA_NAMES + _LEGACY + tuple(_NEW)


def shape_values(tickets, names=STATIC):
    """조합마다 모양 값. {이름: (M,) 정수}"""
    tickets = np.sort(np.asarray(tickets, np.int64).reshape(-1, 6), 1)
    out = static_values(tickets, [n for n in names if n in STATIC_NAMES + EXTRA_NAMES])
    out.update(legacy_pattern_values(tickets, (), [n for n in names if n in _LEGACY]))
    out.update({n: _NEW[n][1](tickets) for n in names if n in _NEW})
    return {n: np.asarray(out[n], np.int64) for n in names}


# ---------------------------------------------------------------- 번호 묶음: 이력으로 정한 번호들이 몇 개 들었나
def _mask(numbers):
    out = np.zeros(46, bool)
    out[np.asarray(numbers, np.int64)] = True
    out[0] = False
    return out


def _seen(draws, t, width, least=1):
    return np.bincount(draws[max(0, t - width) : t].ravel(), minlength=46) >= least


def _ranked(draws, t, width, size, most):
    """최근 width 회에 많이(적게) 나온 번호 size 개. 횟수가 같으면 작은 번호부터."""
    count = np.bincount(draws[max(0, t - width) : t].ravel(), minlength=46)[1:]
    return _mask(1 + np.argsort(-count if most else count, kind="stable")[:size])


def _asleep(draws, t, size):
    """가장 오래 안 나온 번호 size 개."""
    last = np.full(46, -1)
    for i in range(6):
        np.maximum.at(last, draws[:t, i], np.arange(t))
    return _mask(1 + np.argsort(last[1:], kind="stable")[:size])


def _beside(numbers):
    near = np.concatenate([numbers - 1, numbers + 1])
    return _mask(near[(near >= 1) & (near <= 45) & ~np.isin(near, numbers)])


SETS = {
    "last1": ("직전 회차 번호", lambda d, b, t: _mask(d[t - 1])),
    "last1_bonus": ("직전 회차 번호와 보너스", lambda d, b, t: _mask(np.append(d[t - 1], b[t - 1]))),
    "last2": ("2회 전 번호", lambda d, b, t: _mask(d[t - 2])),
    "last3": ("3회 전 번호", lambda d, b, t: _mask(d[t - 3])),
    "beside": ("직전 회차 번호의 바로 옆 번호", lambda d, b, t: _beside(d[t - 1])),
    "same_digit": ("직전 회차와 끝수가 같은 번호", lambda d, b, t: _mask(np.flatnonzero(np.isin(_NUMBER % 10, d[t - 1] % 10)))),
    "same_row": ("직전 회차와 용지 줄이 같은 번호", lambda d, b, t: _mask(np.flatnonzero(np.isin(_ROW, _ROW[d[t - 1]])))),
    "same_column": ("직전 회차와 용지 칸이 같은 번호", lambda d, b, t: _mask(np.flatnonzero(np.isin(_COLUMN, _COLUMN[d[t - 1]])))),
    "bonus10": ("최근 10회 보너스 번호", lambda d, b, t: _mask(b[t - 10 : t])),
    "twice5": ("최근 5회에 두 번 이상 나온 번호", lambda d, b, t: _seen(d, t, 5, 2)),
    "twice10": ("최근 10회에 두 번 이상 나온 번호", lambda d, b, t: _seen(d, t, 10, 2)),
    "thrice10": ("최근 10회에 세 번 이상 나온 번호", lambda d, b, t: _seen(d, t, 10, 3)),
    "asleep10": ("가장 오래 안 나온 번호 10개", lambda d, b, t: _asleep(d, t, 10)),
}
for _n in (3, 5, 10, 15):
    SETS[f"recent{_n}"] = (f"최근 {_n}회에 나온 번호", lambda d, b, t, n=_n: _seen(d, t, n))
for _n, _text in ((20, "최근 20회"), (50, "최근 50회"), (100, "최근 100회"), (10**6, "역대")):
    _key = "all" if _n > 1000 else _n
    SETS[f"hot{_key}"] = (f"{_text} 가장 많이 나온 번호 15개", lambda d, b, t, n=_n: _ranked(d, t, n, 15, True))
    SETS[f"cold{_key}"] = (f"{_text} 가장 적게 나온 번호 15개", lambda d, b, t, n=_n: _ranked(d, t, n, 15, False))
# 번호 m 개짜리 묶음에서 j 개가 든 조합의 비율 _SHARE[m, j]
_SHARE = np.array([[comb(m, j) * comb(45 - m, 6 - j) / TOTAL for j in range(7)] for m in range(46)])

# ---------------------------------------------------------------- 과거 1등과의 일치
WINDOWS = {"match_all": ("과거 1등과 같은 번호", None)}
WINDOWS.update({f"match_{w}": (f"최근 {w}회 1등과 같은 번호", w) for w in (200, 100, 50)})


def neighbours(ticket):
    """ticket 과 6개, 5개, 4개 같은 조합의 번호(_rank) 묶음 셋. 각각 1, 234, 11115 개다."""
    ticket = np.sort(np.asarray(ticket, np.int64))
    others = np.setdiff1d(np.arange(1, 46), ticket)
    five, four, pairs = ticket[_KEEP5], ticket[_KEEP4], others[_PAIRS39]
    return (
        _rank(ticket[None]),
        _rank(np.concatenate([np.repeat(five, 39, 0), np.tile(others, 6)[:, None]], 1)),
        _rank(np.concatenate([np.repeat(four, len(pairs), 0), np.tile(pairs, (15, 1))], 1)),
    )


class _Near:
    """최근 width 회 1등과 4개, 5개, 6개 이상 같은 조합의 수를 회차마다 정확히 센다."""

    def __init__(self, width):
        self.width, self.log = width, []
        self.count = {k: np.zeros(TOTAL, np.uint8) for k in (4, 5, 6)}
        self.size = dict.fromkeys((4, 5, 6), 0)

    def add(self, near):
        six, five, four = near
        for k, ranks in ((6, six), (5, np.concatenate([six, five])), (4, np.concatenate([six, five, four]))):
            self.size[k] += int((self.count[k][ranks] == 0).sum())
            self.count[k][ranks] += 1
        self.log.append(near)
        if self.width and len(self.log) > self.width:
            six, five, four = self.log.pop(0)
            for k, ranks in ((6, six), (5, np.concatenate([six, five])), (4, np.concatenate([six, five, four]))):
                self.count[k][ranks] -= 1
                self.size[k] -= int((self.count[k][ranks] == 0).sum())

    def value(self, ranks):
        """3(3개 이하), 4, 5, 6"""
        return 3 + sum((self.count[k][ranks] > 0).astype(np.int64) for k in (4, 5, 6))

    def share(self):
        four, five, six = (self.size[k] / TOTAL for k in (4, 5, 6))
        return np.array([0, 0, 0, 1 - four, four - five, five - six, six])


# ---------------------------------------------------------------- 단계 시험
def _rows(name, values, share, now):
    """한 패턴의 모든 단계. values 회차별 1등의 값, share 회차별(또는 한 줄) 값의 비율, now 다음 회차에서의 비율."""
    from scipy.stats import binom

    rounds, out = len(values), []
    for side in ("이상", "이하"):
        high = side == "이상"
        tail = np.cumsum(share[:, ::-1], 1)[:, ::-1] if high else np.cumsum(share, 1)
        ahead = np.cumsum(now[::-1])[::-1] if high else np.cumsum(now)
        last = 0.0
        for k in range(len(now) - 1, 0, -1) if high else range(len(now) - 1):
            # 값이 촘촘한 패턴은 지우는 양이 10% 넘게 달라질 때만 새 단계로 친다.
            if not (0 if name in WINDOWS else LEAST) < ahead[k] <= MOST or ahead[k] < last * (
                1.1 if len(now) > 25 else 1 + 1e-9
            ):
                continue
            last = float(ahead[k])
            hit = values >= k if high else values <= k
            chance = np.broadcast_to(tail[:, k], rounds)
            caught, expected = int(hit.sum()), float(chance.sum())
            out.append(
                {
                    "name": name,
                    "side": side,
                    "k": k,
                    "removed": round(last * TOTAL),
                    "caught": caught,
                    "expected": expected,
                    "recent": [int(hit[-RECENT:].sum()), float(chance[-RECENT:].sum())],
                    # 회차마다 비율이 달라도 평균 비율의 이항 확률은 실제보다 작지 않아 안전한 쪽이다.
                    "luck": float(binom.cdf(caught, rounds, min(expected / rounds, 1.0))),
                }
            )
    return out


def evaluate(draws, bonus, counts=None):
    """1~R회 당첨번호로 모든 단계를 시험한다. draws (R, 6), bonus (R,). 통과한 단계의 목록과 성적표를 돌려준다."""
    draws, bonus = np.sort(np.asarray(draws, np.int64), 1), np.asarray(bonus, np.int64)
    total, start = len(draws), FIRST - 1
    if total <= start:
        raise ValueError(f"단계 시험에는 {FIRST}회 이상의 당첨 기록이 필요합니다")
    counts = load_counts() if counts is None else counts
    rows, labels = [], {}
    for name, values in shape_values(draws[start:]).items():
        now = np.zeros(max(map(int, counts[name])) + 1)
        for value, count in counts[name].items():
            now[int(value)] = count / TOTAL
        labels[name] = _NEW[name][0] if name in _NEW else ledger_label(name).split(" (옛")[0]
        rows += _rows(name, values, now[None], now)
    for name, (text, rule) in SETS.items():
        masks = np.stack([rule(draws, bonus, t) for t in range(start, total + 1)])
        share = _SHARE[masks.sum(1)]
        values = masks[np.arange(total - start)[:, None], draws[start:]].sum(1)
        labels[name] = text
        rows += _rows(name, values, share[:-1], share[-1])
    near = [neighbours(ticket) for ticket in draws]
    own = np.array([n[0][0] for n in near])
    for name, (text, width) in WINDOWS.items():
        state, values, share = _Near(width), [], []
        for t in range(total):
            if t >= start:
                values.append(int(state.value(own[t])))
                share.append(state.share())
            state.add(near[t])
        labels[name] = text
        rows += _rows(name, np.array(values), np.array(share), state.share())
    need = CHANCE / max(TESTED, len(rows))
    for row in rows:
        row["passed"] = row["luck"] < need
    return {"round": total, "first": FIRST, "rounds": total - start, "need": need, "labels": labels, "rows": rows}


def blocked(tickets, rules, draws, bonus):
    """통과한 단계 rules 가운데 하나라도 걸리는 조합이면 True. draws 는 이 후보를 만들 때까지의 당첨 기록이다."""
    tickets = np.sort(np.asarray(tickets, np.int64).reshape(-1, 6), 1)
    draws, bonus = np.sort(np.asarray(draws, np.int64), 1), np.asarray(bonus, np.int64)
    out = np.zeros(len(tickets), bool)
    cache = {}
    for rule in rules:
        name = rule["name"]
        if name not in cache:
            if name in SETS:
                cache[name] = SETS[name][1](draws, bonus, len(draws))[tickets].sum(1)
            elif name in WINDOWS:
                state = _Near(None)
                for ticket in draws[-(WINDOWS[name][1] or len(draws)) :]:
                    state.add(neighbours(ticket))
                cache[name] = state.value(_rank(tickets))
            else:
                cache[name] = shape_values(tickets, (name,))[name]
        out |= cache[name] >= rule["k"] if rule["side"] == "이상" else cache[name] <= rule["k"]
    return out


# ---------------------------------------------------------------- 저장과 매주 갱신
def load_counts(path=COUNTS_PATH):
    """모양 값마다 814만 조합 가운데 몇 개인지. 회차와 상관없는 고정 값이다(src/scripts/build_stage_counts.py)."""
    with open(path, encoding="utf-8") as f:
        counts = json.load(f)
    if set(counts) != set(STATIC) or any(sum(c.values()) != TOTAL for c in counts.values()):
        raise ValueError("단계 시험용 조합 수 표가 패턴 목록과 맞지 않습니다. build_stage_counts.py 로 다시 만드세요")
    return counts


def load(path=PATH):
    """저장된 시험 결과. 없거나 깨졌거나 패턴 목록이 지금과 다르면 None."""
    try:
        with open(path, encoding="utf-8") as f:
            result = json.load(f)
        known = set(result["labels"]) == {*STATIC, *SETS, *WINDOWS}
        if (
            known
            and type(result["round"]) is int
            and isinstance(result["rows"], list)
            and isinstance(result["used"], dict)
        ):
            return result
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def in_force(round_number, path=PATH):
    """round_number 회까지의 기록으로 후보를 만들 때 적용할 단계. 그때까지 마지막으로 한 시험에서 통과한 것이다."""
    used = (load(path) or {"used": {}})["used"]
    tested = [int(r) for r in used if int(r) <= round_number]
    return used[str(max(tested))] if tested else []


def refresh(db_manager, path=PATH):
    """새 회차가 들어왔으면 모든 단계를 다시 시험해 저장한다. 통과하거나 빠진 단계를 changes 에 남긴다."""
    records = sorted(db_manager.get_numbers_with_bonus())
    rounds = [int(r) for r, _ in records]
    if rounds != list(range(1, len(rounds) + 1)):
        raise ValueError("당첨 기록에 빠진 회차가 있어 단계 시험을 할 수 없습니다")
    numbers = np.array([n for _, n in records], np.int64)
    history = hashlib.sha256(numbers.tobytes()).hexdigest()[:16]
    before = load(path)
    if before and before.get("history") == history:
        return before
    result = {"history": history, **evaluate(numbers[:, :6], numbers[:, 6])}

    def passed(rows):
        return {
            (r["name"], r["side"], r["k"]): f"{result['labels'].get(r['name'])} {r['k']} {r['side']}"
            for r in rows
            if r["passed"]
        }

    old, new = passed(before["rows"]) if before else {}, passed(result["rows"])
    result["changes"] = {"in": [new[k] for k in new if k not in old], "out": [old[k] for k in old if k not in new]}
    # 회차마다 적용한 단계를 남겨, 지난 회차의 후보도 그때와 똑같이 다시 만들 수 있게 한다.
    used = [{"name": name, "side": side, "k": k} for name, side, k in new]
    result["used"] = {**(before["used"] if before else {}), str(result["round"]): used}
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(temporary, path)
    logging.getLogger(__name__).info(
        f"[단계 시험] {result['round']}회까지 단계 {len(result['rows']):,}개 가운데 통과 {len(new)}개"
        f" (새로 통과 {len(result['changes']['in'])}, 빠짐 {len(result['changes']['out'])})"
    )
    return result
