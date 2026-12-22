"""주간 작업이 계산한 ML 번호 선호도(45개)를 저장하고 읽는다.

주간 작업, 매시 발행, 대시보드 버튼이 같은 회차에 같은 가중을 쓰도록 읽는 곳을 하나로 둔다.
신호는 다양성 선택의 보조 가중치이며 당첨 예측이 아니다.
"""

import json
import logging
import os

import numpy as np

SIGNAL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "ml_signal.json"
)


def save_weekly_signal(next_round, signal, path=None):
    """다음 회차에 쓸 신호를 저장한다. 도중에 멈춰도 반쯤 쓴 파일이 남지 않게 교체로 끝낸다."""
    values = np.asarray(signal, dtype=np.float64)
    if values.shape != (45,) or not np.isfinite(values).all():
        raise ValueError("ML 신호는 유한한 값 45개여야 합니다")
    path = path or SIGNAL_PATH
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump({"round": int(next_round), "signal": values.tolist()}, handle)
    os.replace(temporary, path)


def load_weekly_signal(next_round, path=None):
    """같은 회차용 신호만 돌려준다. 없거나 다른 회차 것이면 None, 깨졌으면 경고하고 None."""
    path = path or SIGNAL_PATH
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
        if int(record["round"]) != int(next_round):
            return None
        signal = np.array(record["signal"], dtype=np.float64)
        if signal.shape != (45,) or not np.isfinite(signal).all():
            raise ValueError("값 45개가 아니거나 유한하지 않습니다")
        return signal
    except (KeyError, OSError, TypeError, ValueError) as exc:
        logging.warning("[ML 신호] 읽지 못해 보조 가중 없이 진행합니다: %s", exc)
        return None


__all__ = ["load_weekly_signal", "save_weekly_signal"]
