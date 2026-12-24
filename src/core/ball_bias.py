"""추첨기나 공에 흠이 생겨 어떤 번호가 더 나오기 시작하면 알아채고, 그럴 가능성이 클수록 그 번호가 든 표를 먼저 고르게 한다.

공 추첨에서 실제로 있었던 일이다. 중국 대락투는 2007~2013년 내내 초록 공(29~35번)이 1.40배 나왔고, 폴란드 멀티는 1996~1997년에
은색 공(50~59번)이 0.55배만 나오다 공을 한 색으로 바꾼 날 멈췄다. 둘 다 공 색 하나가 통째로 치우쳤으므로 색마다의 버릇을 먼저 본다.
우리 추첨은 아직 울린 적이 없다(docs/BALL_BIAS.md).

지난 추첨만으로 번호마다의 무게를 배우고, 그 무게가 다음 추첨에 준 가능성이 '고르게'의 몇 배였는지 곱해 간다.
흠이 언제 생길지 모르므로 GAP 회마다 새로 배우기 시작하고, 그 값을 모두 더해 R 로 삼는다. 흠이 없으면 R 의 평균이 추첨한 횟수라서,
T번 안에 LIMIT 를 넘을 가능성은 T / LIMIT 를 넘지 못한다.
추첨기 한 대에만 흠이 있으면 그 추첨기를 쓰는 회차에만 나타나므로, 세 대를 이은 한 줄과 추첨기마다의 줄을 함께 잰다.
"""

from datetime import date, timedelta
from math import comb, log

import numpy as np

FIRST = 733  # 지금의 추첨기(비너스 RL2)를 쓰기 시작한 회차. 그 앞의 기록은 다른 기계의 것이다. 기계를 바꾸면 고친다.
LIMIT = 52_000  # 흠이 없을 때 앞으로 10년(520회) 안에 잘못 울릴 가능성이 1.4% 를 넘지 않는 문턱
GAP = 8  # 이만큼의 회차마다 새로 배우기 시작한다.
WHOLE = 0.7  # 처음 믿음: 세 대에 함께 나타나는 흠(공)에 0.7, 한 대에만 나타나는 흠(추첨기)에 0.3
# 한 회차에 흠이 생기는 비율(다른 나라 추첨 136줄기 43만 번에 가장 잘 맞은 값)과 사라지는 비율(실제 흠 네 번은 평균 879회 이어졌다)
STARTS, ENDS = 0.0001, 0.001
KEEP = 5_000  # 흠이 있을 때 묶음 고르기 단추는 후보 가운데 가장 많이 나올 이만큼에서 고른다.
EXTREME = 0.1  # 그때 버릇의 무게에 섞는 '드문 정도'의 몫

# 추첨기 세 대를 한 달씩 돌려 쓴다. 733~835회는 차례가 일정하지 않아 (시작 회차, 호기)로 적고, 그 뒤는 추첨한 달로 셈한다
# (1월 1호기, 2월 2호기, 3월 3호기, 4월 1호기). 836~1255회 420회 가운데 이 차례를 벗어난 18회만 따로 적는다.
_TURNS = (
    (733, 3), (740, 1), (744, 2), (748, 1), (753, 3), (757, 1), (761, 2), (766, 1), (770, 3), (775, 2), (779, 1), (783, 3),
    (788, 2), (792, 3), (796, 2), (801, 1), (805, 3), (809, 2), (814, 1), (818, 3), (822, 2), (827, 1), (831, 3), (835, 2),
)  # fmt: skip
_SWAPPED = {914: 2, 927: 2, 1023: 3, 1105: 3, 1118: 3, **dict.fromkeys(range(996, 1001), 2),
            **dict.fromkeys(range(1001, 1005), 3), **dict.fromkeys(range(1005, 1009), 2)}  # fmt: skip

# 흠의 모양을 미리 알 수 없어 여러 가지를 함께 재고, 잘 맞힌 것에 무게를 더 준다.
_SIZES = np.array([0.08, 0.2, 0.4])  # 번호마다의 차이가 얼마나 클 것으로 보나(로그)
_WAVE = np.arange(1, 9)  # 이웃한 번호가 함께 움직이는 버릇을 그리는 물결 여덟 개
_SHAPES = np.sqrt(2 / 45) * np.cos(np.pi * _WAVE[:, None] * (np.arange(45) + 0.5) / 45)
_ROOM = 1 / (1 + (_WAVE / 3) ** 4)
_ROOM = _ROOM * 45 / _ROOM.sum()
_PAINT = np.array(
    [
        [low <= n <= high for n in range(1, 46)]  # 공 색: 노랑, 파랑, 빨강, 검정, 초록
        for low, high in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 45))
    ],
    dtype=float,
)
_TRUST = np.repeat(np.log([0.5 / 3, 0.25 / 3, 0.25 / 3]), 3)  # 처음 믿음: 색 절반, 이웃 물결과 번호 하나씩 4분의 1


def machine(round_number):
    """그 회차에 쓰는 추첨기(1, 2, 3호기)"""
    if round_number < 836:
        return next((number for start, number in reversed(_TURNS) if start <= round_number), 0)
    month = (date(2002, 12, 7) + timedelta(weeks=round_number - 1)).month
    return _SWAPPED.get(round_number, (month - 1) % 3 + 1)


def _learned(counts, seen):
    """지금까지의 횟수로 어림한 번호별 무게(로그). (배움, 재는 법, 45)"""
    known = (seen * (7 / 45) * (38 / 45) * 45 / 44)[:, None, None]
    paint = (counts @ _PAINT.T)[:, None, :] / (known * _PAINT.sum(1) + 1 / _SIZES[:, None] ** 2) @ _PAINT
    waves = (counts @ _SHAPES.T)[:, None, :] / (known + 1 / (_SIZES[:, None] ** 2 * _ROOM)) @ _SHAPES
    single = counts[:, None, :] / (known + 1 / _SIZES[:, None] ** 2)
    return np.concatenate([paint, waves, single], axis=1)


def _gain(learned, numbers):
    """배운 무게대로 뽑힐 때 이 번호들이 나올 가능성이 고르게 뽑힐 때의 몇 배인지(로그)."""
    weights, size = np.exp(learned), len(numbers)
    powers, power = [], weights
    for _ in range(size):
        powers.append(power.sum(-1))
        power = power * weights
    ways = [np.ones(learned.shape[:-1])]  # 번호 k개를 고르는 모든 방법의 무게를 더한 값(뉴턴 항등식)
    for k in range(1, size + 1):
        ways.append(sum((-1) ** (i - 1) * ways[k - i] * powers[i - 1] for i in range(1, k + 1)) / k)
    return log(comb(45, size)) - np.log(ways[size]) + learned[..., numbers - 1].sum(-1)


def _follow(rows):
    """추첨 한 줄을 GAP 회마다 새로 배우기 시작하며 따라간다. 추첨마다 그 앞의 값(로그), 마지막의 배움별 값(로그)과 무게를 돌려준다."""
    starts = len(rows) // GAP + 1
    counts, seen, score, values = np.zeros((starts, 45)), np.zeros(starts), np.full((starts, len(_TRUST)), log(GAP)), []
    for turn, numbers in enumerate(rows):
        live = turn // GAP + 1
        values.append(np.logaddexp.reduce(_TRUST + score[:live], axis=None))
        score[:live] += _gain(_learned(counts[:live], seen[:live]), numbers)
        counts[:live] -= len(numbers) / 45
        counts[:live, numbers - 1] += 1
        seen[:live] += 1
    values.append(np.logaddexp.reduce(_TRUST + score, axis=None))
    return np.array(values), _TRUST + score, _learned(counts, seen)


def measure(draws):
    """FIRST 회부터 빠짐없이 줄 세운 추첨 번호(보너스가 있으면 7개)로, 다음 추첨에 흠이 있는지 잰다.

    돌려주는 값: on(울렸는지), value(R 의 로그), limit(문턱의 로그), peak(지금까지 가장 높던 값), chance(다음 추첨에 흠이 있을 가능성),
    weights(흠이 있다면 그 번호별 무게, 로그)
    """
    rows = [np.array([n for n in row if n > 0], np.int64) for row in draws]  # 보너스를 모르는 회차는 여섯 개로 잰다.
    used = np.array([machine(FIRST + i) for i in range(len(rows) + 1)])
    total, parts = np.full(len(rows) + 1, -np.inf), []
    for number in (0, 1, 2, 3):  # 0 은 세 대를 모두 이은 한 줄이다.
        mine = np.ones(len(rows), bool) if number == 0 else used[:-1] == number
        values, score, learned = _follow([row for row, yes in zip(rows, mine) if yes])
        trust = log(WHOLE if number == 0 else 1 - WHOLE)
        total = np.logaddexp(total, trust + values[np.concatenate([[0], np.cumsum(mine)])])
        if number in (0, used[-1]):  # 다음에 쓰지 않는 추첨기의 흠은 다음 추첨과 상관없다.
            parts.append((trust + score, learned))
    value, now = float(total[-1]), np.logaddexp.reduce([np.logaddexp.reduce(score, axis=None) for score, _ in parts])
    # 있던 흠이 지난 어느 회차에 사라졌을 가능성까지 견준다. 그래서 흠이 사라지면 몇 해가 아니라 몇 달 안에 꺼진다.
    ended = log(ENDS) + (np.logaddexp.reduce(total[:-1]) if len(rows) else -np.inf)
    chance = float(np.exp(now - np.logaddexp.reduce([value, ended, -log(STARTS)])))
    return {
        "on": value >= log(LIMIT) and chance >= 0.5,
        "value": value,
        "limit": log(LIMIT),
        "peak": float(total.max()),
        "chance": chance,
        "weights": sum(np.einsum("sk,skn->n", np.exp(score - now), learned) for score, learned in parts),
    }


def likely(combos, quality, weights, keep=None):
    """combos 가운데 버릇에 가장 맞는 keep개(정하지 않으면 KEEP개)의 자리. 버릇이 비슷하면 quality 가 큰(더 흔한) 쪽이다."""
    keep = keep or KEEP
    if len(combos) <= keep:
        return np.arange(len(combos))
    lean = np.concatenate([[0.0], weights]).astype(np.float32)[combos].sum(axis=1)
    extreme = (quality.mean() - quality) / (quality.std() or 1)
    return np.sort(np.argpartition(EXTREME * lean.std() * extreme - lean, keep - 1)[:keep])
