"""추첨 방송에서 센 공의 색으로, 한 색이 덜 떠오르거나 더 떠오르기 시작했는지 지켜본다.

추첨기 구멍 앞에는 한 회차에 공이 700번 넘게 지나간다. 그 색의 몫을 통에 남은 공의 몫과 견준다. 한 회차에 공 7개뿐인 번호 기록으로는
몇 해가 걸리는 흠도 몇 주에서 몇 달 안에 보인다. 세는 일은 이 PC 에서 src/scripts/watch_broadcast.py 가 하고, 여기서는 쌓인
파일만 읽는다. 그래서 서버에서도 돈다(docs/BROADCAST_WATCH.md).

놓은 것: 구멍 앞에 덜 오는 색은 그만큼 덜 뽑힌다. 흠이 있던 다른 나라의 영상으로 확인하지는 못했다.
"""

import json
import os

import numpy as np

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "broadcast_colors.json")
FIRST = 1256  # 이 회차부터 지켜본다. 그 앞(1186~1255회)은 색마다 보이는 정도와 회차끼리의 흔들림을 맞추는 데 쓴다.
LIMIT = 18.0  # 문턱(로그). 기준 회차를 202가지로 반씩 나눠 지켜봤을 때 가장 크게 오른 값은 14.7 이었다.
COLORS = ("노란", "파란", "빨간", "검은", "초록")
_BALLS = np.array([10.0, 10.0, 10.0, 10.0, 5.0])  # 색마다의 공 수
_NUMBERS = np.repeat(np.arange(5), _BALLS.astype(int))  # 번호마다의 색
# 눈이 색을 헷갈리는 정도: 진짜 색(줄)을 무슨 색으로 읽었나(칸). 사람이 다시 본 공 102개로 쟀다.
_MIXED = np.array([[16, 1, 0, 2, 0], [1, 24, 1, 2, 0], [1, 1, 20, 0, 0], [6, 0, 0, 13, 0], [2, 0, 0, 0, 12.0]])
_MIXED = _MIXED + 0.5 * np.eye(5) + 0.05
_MIXED /= _MIXED.sum(1, keepdims=True)
# 흠의 모양: 색, 떠오르는 배율, 얼마나 자주 보이나. 공 묶음 다섯 벌을 돌려 쓰므로 한 벌에만 흠이 있는 때도 함께 잰다.
_TIMES = (0.5, 0.6, 0.7, 0.8, 1.25, 1.4, 1.6, 2.0)
_FLAWS = [(color, times, often) for often in (1.0, 0.2) for color in range(5) for times in _TIMES]
_SWAP = 0.3  # 노랑과 검정은 조명에 따라 서로 바뀌어 보인다. 그 방향의 차이는 이만큼(로그) 더 흔들릴 수 있다고 본다.


def load(path=None):
    """쌓인 기록. 없으면 빈 것"""
    try:
        with open(path or PATH, encoding="utf-8") as f:
            found = json.load(f)
        if isinstance(found.get("rounds"), dict):
            return found
    except (OSError, ValueError, AttributeError):
        pass
    return {"rounds": {}}


def add(round_number, record, path=None):
    """한 회차의 기록을 쌓는다."""
    path, data = path or PATH, load(path)
    data["note"] = ("회차마다 추첨기 구멍 앞에 온 공. drawn: 뽑힌 일곱 공의 색(0 노랑, 1 파랑, 2 빨강, 3 검정, 4 초록), "
                    "seen: 공이 0~6개 뽑혔을 때 본 색마다의 횟수, screen: 배경의 밝기 셋과 색의 또렷함")
    data["rounds"] = dict(sorted({**data["rounds"], str(round_number): record}.items(), key=lambda item: int(item[0])))
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        f.write('{\n "note": ' + json.dumps(data["note"], ensure_ascii=False) + ',\n "rounds": {\n')
        f.write(",\n".join(f'  "{r}": {json.dumps(row)}' for r, row in data["rounds"].items()) + "\n }\n}\n")
    os.replace(temporary, path)


def _even(logs):
    """공 수로 잰 평균을 빼서, 다섯 색의 몫만 남긴다."""
    return logs - (logs @ (_BALLS / _BALLS.sum()))[..., None]


def _shift(color, times):
    """한 색이 times 배로 떠오를 때 눈에 보이는 색마다의 변화(로그)"""
    flawed = _BALLS.copy()
    flawed[color] *= times
    after, before = flawed @ _MIXED, _BALLS @ _MIXED
    return _even(np.log(after / after.sum() / (before / before.sum())))


def _logs(rows, base):
    """회차마다 색의 (본 수 / 통에 남은 공대로라면 보였을 수)의 로그. 색마다 보이는 정도는 base 회차로 맞춘다."""
    seen = np.array([row["seen"] for row in rows], float)  # (회차, 뽑힌 공의 수, 색)
    drawn = np.eye(5)[np.array([row["drawn"] for row in rows])]
    left = _BALLS - np.concatenate([np.zeros((len(rows), 1, 5)), drawn.cumsum(1)[:, :6]], 1)
    share, total, visible = left @ _MIXED, seen.sum(2, keepdims=True), np.ones(5)

    def expected():
        each = share * visible
        return (each / each.sum(2, keepdims=True) * total).sum(1)

    for _ in range(12):
        visible = visible * seen[base].sum((0, 1)) / expected()[base].sum(0)
        visible /= visible.mean()
    return _even(np.log(np.maximum(seen.sum(1), 0.5) / expected()))


def _watch(rows, base, new):
    """base 회차로 기준을 맞추고 new 회차를 차례로 지켜본다. 회차마다 흠의 모양별 값(로그) (회차, 모양)"""
    logs, screen = _logs(rows, base), np.array([row["screen"] for row in rows], float)
    normal, spread = screen[base].mean(0), screen[base].std(0)
    light = np.column_stack([np.ones(len(rows)), np.clip((screen - normal) / spread, -2.5, 2.5)])  # 화면 밝기의 몫
    inner = light[base].T @ light[base] + np.diag([0.0, 3, 3, 3, 3])
    rest = logs - light @ np.linalg.solve(inner, light[base].T @ logs[base])
    swap = _even(np.array([1 / (_BALLS @ _MIXED)[0], 0, 0, -1 / (_BALLS @ _MIXED)[3], 0]))
    swap /= np.linalg.norm(swap)
    size = len(base)
    noise = np.cov(rest[base].T) * size / (size - 5) * (1 + 1 / size) * 1.25 + _SWAP**2 * np.outer(swap, swap)
    sure = np.linalg.pinv(noise)
    moves, often = np.array([_shift(color, times) for color, times, _ in _FLAWS]), np.array([flaw[2] for flaw in _FLAWS])
    gain = np.exp(np.clip(rest[new] @ sure @ moves.T - 0.5 * np.einsum("ij,jk,ik->i", moves, sure, moves), -50, 50))
    gain = np.log(1 - often + often * gain)
    values, value = [], np.full(len(_FLAWS), -np.inf)
    for row in gain:
        value = np.logaddexp(0, value) + row
        values.append(value)
    return np.array(values).reshape(-1, len(_FLAWS))


def measure(until=None, path=None):
    """until 회까지의 기록으로 지금 한 색에 흠이 있는지 잰다.

    돌려주는 값: on(울렸는지), value(감시값의 로그), limit(문턱), rounds(지켜본 회차 수), weights(번호마다의 무게, 로그),
    flaw(가장 그럴듯한 흠: 색, 배율, 보이는 잦기)
    """
    records = {int(r): row for r, row in load(path)["rounds"].items() if until is None or int(r) <= until}
    numbers = sorted(records)
    base, new = ([i for i, r in enumerate(numbers) if (r >= FIRST) == late] for late in (False, True))
    quiet = {"on": False, "value": None, "limit": LIMIT, "rounds": len(new), "weights": np.zeros(45), "flaw": None}
    if len(base) < 30 or not new:
        return quiet
    last = _watch([records[r] for r in numbers], base, new)[-1]
    value = float(np.logaddexp.reduce(last) - np.log(len(_FLAWS)))
    trust = np.logaddexp(0, last)
    trust = np.exp(trust - np.logaddexp.reduce(trust))
    effect = np.zeros(5)
    for (color, times, often), part in zip(_FLAWS, trust):
        effect[color] += part * np.log(1 - often + often * times)
    return {**quiet, "on": value >= LIMIT, "value": value, "weights": effect[_NUMBERS], "flaw": _FLAWS[int(trust.argmax())]}


def describe(found):
    """기록에 남기는 한 줄"""
    if found["value"] is None:
        return f"[방송 지켜보기] {FIRST}회부터 지켜봅니다. 아직 센 회차가 없습니다"
    text = f"[방송 지켜보기] {found['rounds']}회 지켜봄, 감시값 {found['value']:.1f}, 문턱 {found['limit']:.0f}"
    if not found["on"]:
        return text + " - 조용함"
    color, times, often = found["flaw"]
    when = "" if often == 1 else "다섯 주에 한 번꼴로 "
    return text + f" - 울림: {COLORS[color]} 공이 구멍 앞에 {when}평소의 {times:g}배쯤 옵니다"
