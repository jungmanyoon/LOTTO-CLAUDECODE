"""추첨기나 공에 흠이 생겨 어떤 번호가 더 나오기 시작하면 알아채고, 그동안만 후보를 그 번호 위주로 좁힌다.

공 추첨에서 실제로 있었던 일이다. 중국 대락투는 2007~2013년 내내 초록 공(29~35번)이 1.40배 나왔고, 폴란드 멀티는 1996~1997년에
은색 공(50~59번)이 0.55배만 나오다 공을 한 색으로 바꾼 날 멈췄다. 둘 다 공 색 하나가 통째로 치우쳤으므로 색마다의 버릇을 먼저 본다.
공 색을 뺀 채 다른 나라 추첨 43만 번에 걸면, 울려 있는 동안 위쪽 18.4% 조합에 든 1등이 고르게의 1.36배였다.
우리 추첨은 아직 울린 적이 없다(docs/BALL_BIAS.md).

지난 추첨만으로 번호마다의 무게를 배우고, 그 무게가 다음 추첨에 준 가능성이 '고르게'의 몇 배였는지 곱해 간다.
흠이 언제 생길지 모르므로 회차마다 새로 시작한 값을 모두 더한다: R = (1 + R) x 배율. 흠이 없으면 R 의 평균이 정확히
추첨한 횟수라서, T번 안에 LIMIT 를 넘을 가능성은 T / LIMIT 를 넘지 못한다.
"""

from math import comb, log

import numpy as np

FIRST = 733  # 지금의 추첨기(비너스 RL2)를 쓰기 시작한 회차. 그 앞의 기록은 다른 기계의 것이다. 기계를 바꾸면 고친다.
LIMIT = 52_000  # 흠이 없을 때 감시를 시작하고 10년(520회) 안에 잘못 울릴 가능성이 1% 를 넘지 않는 문턱
LEAST = 0.1  # 배운 무게가 조합끼리 만드는 1등 가능성의 차이(로그의 표준편차)가 이보다 작으면 끈다. 흠이 사라지면 무게가 스스로 줄어든다.
KEEP = 40_000  # 울렸을 때 남기는 후보 수. 평소처럼 드문 모습을 먼저 지우고 남은 후보 안에서 고른다.
EXTREME = 0.05  # 그때 버릇의 무게에 섞는 '드문 정도'의 몫

# 흠의 모양을 미리 알 수 없어 여러 가지를 함께 재고, 잘 맞힌 것에 무게를 더 준다.
_MEMORY = np.array([60.0, 150.0, 400.0, 1000.0])  # 이만큼 지나면 지난 추첨의 몫이 절반이 된다.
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
_EACH = len(_MEMORY) * len(_SIZES)
_TRUST = np.repeat(np.log([0.5 / _EACH, 0.25 / _EACH, 0.25 / _EACH]), _EACH)  # 처음 믿음: 색 절반, 이웃 물결과 번호 하나씩 4분의 1
_TOP = log(LIMIT) + 3 - _TRUST  # 값을 여기서 멈춰, 흠이 사라진 뒤에는 꺼지게 한다. 오래 배운 뒤라면 몇 해 걸린다.


def _learned(counts, seen):
    """지금까지의 횟수로 어림한 번호별 무게(로그). (재는 법, 45)"""
    known = (seen * (7 / 45) * (38 / 45) * 45 / 44)[:, None, None]
    paint = (counts @ _PAINT.T)[:, None, :] / (known * _PAINT.sum(1) + 1 / _SIZES[:, None] ** 2) @ _PAINT
    waves = (counts @ _SHAPES.T)[:, None, :] / (known + 1 / (_SIZES[:, None] ** 2 * _ROOM)) @ _SHAPES
    single = counts[:, None, :] / (known + 1 / _SIZES[:, None] ** 2)
    return np.stack([paint, waves, single]).reshape(3 * _EACH, 45)


def _gain(learned, numbers):
    """배운 무게대로 뽑힐 때 이 번호들이 나올 가능성이 고르게 뽑힐 때의 몇 배인지(로그)."""
    weights, size = np.exp(learned), len(numbers)
    powers = [(weights**p).sum(1) for p in range(1, size + 1)]
    ways = [np.ones(len(learned))]  # 번호 k개를 고르는 모든 방법의 무게를 더한 값(뉴턴 항등식)
    for k in range(1, size + 1):
        ways.append(sum((-1) ** (i - 1) * ways[k - i] * powers[i - 1] for i in range(1, k + 1)) / k)
    return log(comb(45, size)) - np.log(ways[size]) + learned[:, numbers - 1].sum(1)


def measure(draws):
    """오래된 것부터 줄 세운 추첨 번호(보너스가 있으면 7개)로 지금 흠이 있는지 잰다.

    돌려주는 값: on(울렸는지), value(R 의 로그), limit(문턱의 로그), peak(지금까지 가장 높던 값), weights(다음 추첨의 번호별 무게, 로그),
    width(그 무게가 조합끼리 만드는 1등 가능성의 차이)
    """
    counts, seen = np.zeros((len(_MEMORY), 45)), np.zeros(len(_MEMORY))
    fade = 0.5 ** (1 / _MEMORY)
    stacked, value, peak = np.full(3 * _EACH, -np.inf), -np.inf, -np.inf
    for row in draws:
        numbers = np.asarray(row, np.int64)
        numbers = numbers[numbers > 0]  # 보너스를 모르는 회차는 여섯 개로 잰다.
        stacked = np.minimum(np.logaddexp(0, stacked) + _gain(_learned(counts, seen), numbers), _TOP)
        value = float(np.logaddexp.reduce(_TRUST + stacked))
        peak = max(peak, value)
        counts = counts * fade[:, None] - len(numbers) / 45
        counts[:, numbers - 1] += 1
        seen = seen * fade + 1
    share = _TRUST + np.logaddexp(0, stacked)
    weights = np.exp(share - np.logaddexp.reduce(share)) @ _learned(counts, seen)
    width = float(np.sqrt(6 * 39 / 44 * weights.var()))
    return {
        "on": value >= log(LIMIT) and width >= LEAST,
        "value": value,
        "limit": log(LIMIT),
        "peak": peak,
        "weights": weights,
        "width": width,
    }


def narrow(chosen, scores, combos, weights):
    """지우고 남은 후보 chosen 가운데 버릇에 가장 맞는 KEEP개만 남긴다. 버릇이 비슷하면 scores 가 낮은(더 흔한) 쪽을 남긴다."""
    if len(chosen) <= KEEP:
        return chosen
    lean = np.concatenate([[0.0], weights]).astype(np.float32)[combos[chosen]].sum(axis=1)
    extreme = (scores[chosen] - scores[chosen].mean()) / scores[chosen].std()
    return chosen[np.sort(np.argpartition(EXTREME * extreme - lean, KEEP - 1)[:KEEP])]
