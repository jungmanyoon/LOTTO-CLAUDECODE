"""단계 시험이 쓰는 고정 표를 만든다: 모양 값마다 814만 조합 가운데 몇 개인지(configs/stage_value_counts.json).

회차와 상관없는 값이라 패턴 정의(src/core/stage_rules.py 의 STATIC)를 바꿨을 때만 다시 돌린다. 약 2분.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from src.core.extremeness_scorer import ExtremenessScorer  # noqa: E402
from src.core.stage_rules import COUNTS_PATH, STATIC, shape_values  # noqa: E402


def main():
    combos = ExtremenessScorer.all_combinations()
    counts = {name: np.zeros(1, np.int64) for name in STATIC}
    for start in range(0, len(combos), 200_000):
        for name, values in shape_values(combos[start : start + 200_000]).items():
            part = np.bincount(values)
            size = max(len(part), len(counts[name]))
            counts[name] = np.pad(counts[name], (0, size - len(counts[name]))) + np.pad(part, (0, size - len(part)))
    table = {name: {str(v): int(c) for v, c in enumerate(row) if c} for name, row in counts.items()}
    with open(COUNTS_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "{\n"
            + ",\n".join(f"{json.dumps(n)}:{json.dumps(c, separators=(',', ':'))}" for n, c in table.items())
            + "\n}\n"
        )
    print(f"패턴 {len(table)}개, 값 {sum(map(len, table.values())):,}개를 {COUNTS_PATH} 에 저장했습니다")


if __name__ == "__main__":
    main()
