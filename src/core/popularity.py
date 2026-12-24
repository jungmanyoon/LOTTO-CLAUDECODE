"""사람들이 얼마나 많이 사는 조합인지(몰림)를 추정한다.

1등 총액은 함께 당첨된 게임끼리 나눈다. 당첨 확률이 같아도 덜 몰리는 조합이 받는 돈은 더 크다.
회차마다 공개되는 2~5등 당첨 게임 수에는 그 회차 번호와 비슷한 조합이 얼마나 팔렸는지가 들어 있다.
어느 등수의 (당첨 게임 수 / 고르게 팔렸을 때의 기대)는 그 등수에 당첨되는 조합들의 몰림 평균이다.
그래서 조합의 특징을 그 조합들에서 평균 내면 네 등수를 한 벌의 계수로 함께 배울 수 있다.

몰림 1.0이 평균이고, 0.9면 그 조합이 당첨됐을 때 함께 당첨되는 게임이 평균의 90%라는 뜻이다.
당첨 확률과는 관계가 없다. 앞 회차로만 배워 뒤 회차를 맞히는 채점은 src/scripts/validate_popularity.py 에 있다.
"""

import json
import logging
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from math import comb

import numpy as np

from src.core import fast

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "configs", "popularity_model.json"
)
FIRST_ROUND = 262  # 더 앞의 회차까지 넣어 배우면 뒤 회차를 조금 더 못 맞혔다.
AUTO_FLOOR = 0.66  # 팔린 게임의 약 66%는 기계가 고른 자동이라, 아무도 안 고르는 조합도 이 밑으로는 내려가지 않는다.
CHUNK = 100_000

# 특징 묶음과 칸 수. 용지는 가로 7칸이고 gaps 는 번호 차이가 2, 7, 6이나 8인 쌍의 수다.
GROUPS = (
    ("number", 45), ("up_to_12", 7), ("neighbors", 6), ("sum", 11), ("rows", 7), ("columns", 7),
    ("last_digit", 7), ("progression", 7), ("gaps", 3),
)
WIDTH = sum(size for _, size in GROUPS)
_STARTS = np.cumsum([0] + [size for _, size in GROUPS])

_NUMBER = np.arange(46)
_ROW = ((_NUMBER - 1) // 7).astype(np.int8)
_COLUMN_COUNT = 1 << (4 * ((_NUMBER - 1) % 7)).astype(np.int64)  # 칸마다 4비트씩 개수를 모은다.
_DIGIT_COUNT = 1 << (4 * (_NUMBER % 10)).astype(np.int64)

# 등수마다 '맞은 번호 k개 + 나머지 6-k개'를 만드는 자리 표. 5등은 18만 개라 9개에 하나씩 고르게 뽑는다.
_KEPT = {k: np.array(list(combinations(range(6), k))) for k in (3, 4, 5)}
_OTHERS = {k: np.array(list(combinations(range(39), k))) for k in (1, 2, 3)}
_FIFTH = np.concatenate([np.stack([np.full(len(at), kept), at], axis=1) for kept in range(20)
                         for at in [np.arange(kept % 9, len(_OTHERS[3]), 9)]])
TIER_CHANCE = np.array([6, 228, comb(6, 4) * comb(39, 2), comb(6, 3) * comb(39, 3)]) / comb(45, 6)  # 2~5등


def _most_repeated(columns, table, slots):
    packed = table[columns[0]]
    for column in columns[1:]:
        packed = packed + table[column]
    most = packed & 15
    for slot in range(1, slots):
        np.maximum(most, (packed >> (4 * slot)) & 15, out=most)
    return most


def _shapes(rows):
    """오름차순 조합 (n, 6)에서 묶음마다 어느 칸인지와 번호 차이 쌍의 수를 구한다."""
    c = [column.astype(np.int16) for column in rows.T]
    total = sum(c[1:], c[0])
    neighbors = np.zeros(len(rows), np.int8)
    row_count = np.ones(len(rows), np.int8)
    for left, right in zip(c, c[1:]):
        neighbors += right - left == 1
        row_count += _ROW[left] != _ROW[right]
    longest = np.full(len(rows), 2, np.int8)
    gaps = [np.zeros(len(rows), np.int8) for _ in range(3)]
    for i, j in combinations(range(6), 2):
        step = c[j] - c[i]
        gaps[0] += step == 2
        gaps[1] += step == 7
        gaps[2] += (step == 6) | (step == 8)
        length, target = np.full(len(rows), 2, np.int8), c[j] + step
        for later in c[j + 1:]:
            hit = later == target
            length += hit
            target += step * hit
        np.maximum(longest, length, out=longest)
    codes = [
        sum((column <= 12).astype(np.int8) for column in c), neighbors, np.clip((total - 50) // 20, 0, 10), row_count,
        _most_repeated(c, _COLUMN_COUNT, 7), _most_repeated(c, _DIGIT_COUNT, 10), longest,
    ]
    return codes, gaps


def _means(rows):
    """조합들의 특징 평균 (WIDTH,)."""
    codes, gaps = _shapes(rows)
    parts = [np.bincount(rows.ravel(), minlength=46)[1:]]
    parts += [np.bincount(code, minlength=size) for code, (_, size) in zip(codes, GROUPS[1:-1])]
    parts.append([gap.sum(dtype=np.int64) for gap in gaps])
    return np.concatenate(parts) / len(rows)


def tier_tickets(numbers, bonus):
    """그 회차에 2~5등으로 당첨되는 조합들(5등은 9분의 1 표본). 모두 오름차순이다."""
    numbers = np.sort(np.asarray(numbers)).astype(np.int8)
    rest = np.setdiff1d(np.arange(1, 46), numbers).astype(np.int8)

    def join(kept, others):
        rows = np.concatenate([kept, others], axis=1)
        rows.sort(axis=1)
        return rows

    def every(count):
        kept, others = numbers[_KEPT[count]], rest[_OTHERS[6 - count]]
        return join(np.repeat(kept, len(others), axis=0), np.tile(others, (len(kept), 1)))

    five = every(5)
    second = (five == bonus).any(axis=1)
    fifth = join(numbers[_KEPT[3][_FIFTH[:, 0]]], rest[_OTHERS[3][_FIFTH[:, 1]]])
    return five[second], five[~second], every(4), fifth


def crowding(combos, model):
    """조합마다 몰림 추정값. 1.0이 평균이고 낮을수록 당첨됐을 때 덜 나눠 갖는다."""
    rows = np.asarray(combos, dtype=np.int8).reshape(-1, 6)
    weights = np.asarray(model["coefficients"], dtype=np.float32)
    if fast.native:
        return fast.native.crowding(rows, model["constant"], weights, AUTO_FLOOR, fast.THREADS)
    rows = np.sort(rows, axis=1)
    parts = np.split(weights, _STARTS[1:-1])
    number = np.concatenate([[0], parts[0]]).astype(np.float32)
    out = np.empty(len(rows), np.float32)
    for start in range(0, len(rows), CHUNK):
        chunk = rows[start:start + CHUNK]
        codes, gaps = _shapes(chunk)
        score = np.full(len(chunk), model["constant"], np.float32)
        for column in chunk.T:
            score += number[column]
        for code, part in zip(codes, parts[1:-1]):
            score += part[code]
        for gap, weight in zip(gaps, parts[-1]):
            score += weight * gap
        out[start:start + CHUNK] = score
    return np.maximum(out, AUTO_FLOOR)


def training_rows(lotto_db_path):
    """배울 회차들: 회차, 번호, 보너스, 2~5등 당첨 게임 수, 판매 게임 수. 집계가 덜 된 회차는 뺀다."""
    with sqlite3.connect(lotto_db_path) as conn:
        found = conn.execute(
            """SELECT n.round, n.numbers, n.bonus_number, s.second_winners, s.third_winners, s.fourth_winners,
                      s.fifth_winners, s.total_sales
               FROM lotto_numbers n JOIN lotto_statistics s ON s.round = n.round
               WHERE n.round >= ? AND n.bonus_number BETWEEN 1 AND 45
                 AND s.total_sales > 0 AND s.third_prize > 0
                 AND s.second_winners > 0 AND s.third_winners > 0 AND s.fourth_winners > 0 AND s.fifth_winners > 0
               ORDER BY n.round""", (FIRST_ROUND,)).fetchall()
    if not found:
        raise ValueError("몰림을 배울 당첨 통계가 없습니다")
    numbers = np.array([[int(n) for n in row[1].split(",")] for row in found], dtype=np.int8)
    table = np.array([(row[0], *row[2:]) for row in found], dtype=np.float64)
    return {"round": table[:, 0].astype(int), "numbers": np.sort(numbers, axis=1), "bonus": table[:, 1].astype(int),
            "winners": table[:, 2:6], "games": table[:, 6] / 1000}


def measure(rows):
    """회차 x 등수(2~5등) x 특징 평균과, 전체 조합의 특징 평균과 묶음별 크기. 학습에서 가장 오래 걸리는 부분이다."""
    from src.core.extremeness_scorer import ExtremenessScorer

    everything = ExtremenessScorer.all_combinations()
    blocks = [everything[at:at + CHUNK] for at in range(0, len(everything), CHUNK)]
    sizes = np.array([len(block) for block in blocks])
    if fast.native:
        tiers = fast.native.tier_counts(rows["numbers"].astype(np.int8), rows["bonus"].tolist(), fast.THREADS)
        tiers = tiers / np.array([6, 228, comb(6, 4) * comb(39, 2), len(_FIFTH)])[:, None]
        means = fast.native.block_counts(CHUNK, fast.THREADS) / sizes[:, None]
    else:
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            tiers = np.array(list(pool.map(lambda draw: [_means(t) for t in tier_tickets(*draw)],
                                           zip(rows["numbers"], rows["bonus"]))))
            means = np.array(list(pool.map(_means, blocks)))
    overall = np.average(means, axis=0, weights=sizes)
    variance = overall * (1 - overall)  # 0 아니면 1인 특징
    variance[-3:] = [gap.var() for gap in _shapes(everything[::400])[1]]  # 쌍의 수는 2 이상일 수 있다.
    size = np.concatenate([np.full(end - at, np.sqrt(variance[at:end].sum())) for at, end in zip(_STARTS, _STARTS[1:])])
    return tiers - overall, overall, size


def fit(means, overall, size, rows, use=slice(None)):
    """특징 평균과 등수별 (당첨 게임 수 / 기대)로 계수를 배운다. 번호와 모양의 규제 세기는 주변우도로 고른다."""
    expected = rows["games"][use, None] * TIER_CHANCE
    ratio = rows["winners"][use] / expected - 1
    design = means[use] / size
    rounds, tiers, width = design.shape
    is_number = np.arange(width) < GROUPS[0][1]
    left, scales = ratio, None
    for step in range(3):
        # 회차마다 따로 흔들리는 몫(그 주에만 몰린 조합 등)을 등수별 분산과 등수 사이 상관으로 둔다.
        spread = np.maximum((np.median(np.abs(left), axis=0) * 1.4826) ** 2 - np.median(1 / expected, axis=0), 1e-5)
        sd = np.sqrt(1 / expected + spread)
        together = np.corrcoef(np.clip(left / sd, -4, 4).T) + 1e-6 * np.eye(tiers)
        whiten = np.linalg.inv(np.linalg.cholesky(together))
        # 한 조합에만 몰린 회차가 계수를 끌고 가지 않도록 크게 벗어난 값의 무게를 줄인다.
        weight = np.sqrt(np.minimum(1, 3 / np.maximum(np.abs(left / sd), 1e-9))) / sd
        a = np.einsum("ab,tbp->tap", whiten, design * weight[:, :, None]).reshape(-1, width)
        y = np.einsum("ab,tb->ta", whiten, ratio * weight).reshape(-1)
        gram, moment = a.T @ a, a.T @ y

        def solve(pair):
            prior = np.where(is_number, *pair)
            lower = np.linalg.cholesky(gram * np.outer(prior, prior) + np.eye(width))
            half = np.linalg.solve(lower, prior * moment)
            return 0.5 * half @ half - np.log(np.diag(lower)).sum(), prior * np.linalg.solve(lower.T, half)

        if step < 2:  # 모양을 0.13보다 더 풀어 주면 드문 모양을 과하게 믿어, 고른 회차의 1등 1인 금액이 오히려 조금 줄었다.
            scales = max(((n, s) for n in (.02, .04, .06, .08, .11, .15) for s in (.01, .02, .04, .06, .09, .13)),
                         key=lambda pair: solve(pair)[0])
        beta = solve(scales)[1]
        left = ratio - design @ beta
    coefficients = beta / size
    return {"trained_from": int(rows["round"][use][0]), "trained_until": int(rows["round"][use][-1]), "rounds": rounds,
            "constant": round(float(1 - overall @ coefficients), 6),
            "coefficients": [round(float(value), 6) for value in coefficients]}


def _valid(model):
    values = np.asarray(model["coefficients"], dtype=np.float64)
    return values.shape == (WIDTH,) and np.isfinite(values).all() and np.isfinite(float(model["constant"])) \
        and type(model["rounds"]) is type(model["trained_until"]) is int and model["trained_until"] >= FIRST_ROUND


def load_model(cutoff=None, path=None):
    """저장된 모형. 없거나 깨졌거나 cutoff 뒤의 회차로 배운 것이면 기록을 남기고 None."""
    path = path or MODEL_PATH
    try:
        with open(path, encoding="utf-8") as handle:
            model = json.load(handle)
        if not _valid(model):
            raise ValueError("계수가 맞지 않습니다")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("[몰림] 모형을 읽지 못해 몰림을 고려하지 않습니다: %s", exc)
        return None
    if cutoff is not None and model["trained_until"] > cutoff:
        logger.info("[몰림] %s회까지 배운 모형이라 %s회 기준 계산에는 쓰지 않습니다", model["trained_until"], cutoff)
        return None
    return model


def update_model(lotto_db_path, path=None):
    """통계가 모인 새 회차가 있으면 다시 배워 저장하고, 없으면 있던 모형을 돌려준다."""
    path = path or MODEL_PATH
    rows = training_rows(lotto_db_path)
    saved = load_model(path=path) if os.path.exists(path) else None
    if saved and saved["trained_until"] >= rows["round"][-1] and saved["rounds"] == len(rows["round"]):  # 뒤늦게 채워진 회차도 배운다.
        return saved
    if saved and saved["rounds"] > len(rows["round"]):
        raise ValueError(f"통계가 있는 회차가 {saved['rounds']}개에서 {len(rows['round'])}개로 줄어 몰림을 다시 배우지 않습니다")
    model = fit(*measure(rows), rows)
    if not _valid(model):
        raise ValueError("몰림 모형 학습 결과가 유효하지 않습니다")
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(model, handle, indent=1)
    os.replace(temporary, path)
    logger.info("[몰림] %s~%s회 %s개 회차로 다시 배웠습니다", model["trained_from"], model["trained_until"], model["rounds"])
    return model
