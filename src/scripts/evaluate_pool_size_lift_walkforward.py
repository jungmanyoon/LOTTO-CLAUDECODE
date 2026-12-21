"""풀 크기(K)별 '1등 확률 배율'을 사전(walk-forward)으로 한 번에 측정한다.

회차 t마다 t 이전 당첨번호로만 점수기를 맞추고, 고정 균등 표본 점수의 분위로 K별 경계를 정한 뒤
그 회차 1등 조합이 각 풀 안에 들었는지 본다. 1등 확률 배율 = 평균(남음 / 풀 비율), 1.0 = 무작위.
같은 회차 점수를 모든 K가 공유하므로 K 사이 비교는 짝지은 비교다.

가중치는 첫 평가 시점 전에 튜닝을 마친 기록이 있을 때만 평가한다.

사용: python -m src.scripts.evaluate_pool_size_lift_walkforward --db <당첨DB> --weights <json>
"""

import argparse
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from src.core.extremeness_scorer import ExtremenessScorer
from src.scripts.evaluate_extremeness_pool_lift_walkforward import _scorer

TOTAL = math.comb(45, 6)
DEFAULT_KS = (200_000, 300_000, 500_000, 750_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000, 4_000_000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/lotto_numbers.db")
    parser.add_argument("--weights", default="configs/extremeness_weights.json")
    parser.add_argument("--start", type=int, default=301)
    parser.add_argument("--sample", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--ks", default=",".join(str(k) for k in DEFAULT_KS))
    parser.add_argument("--output", default="reports/jackpot_lift_20260927/pool_size_curve.json")
    args = parser.parse_args()

    ks = [int(k) for k in args.ks.split(",")]
    rows = sqlite3.connect(args.db).execute("select round, numbers from lotto_numbers order by round").fetchall()
    if not 2 <= args.start < len(rows):
        parser.error("Need training data and at least two evaluation draws")
    draws = np.array([sorted(int(x) for x in str(n).strip("[]").replace(" ", "").split(",")) for _, n in rows],
                     dtype=np.int16)
    combos = ExtremenessScorer.all_combinations()
    sample = np.asarray(combos[np.sort(np.random.default_rng(args.seed).choice(len(combos), args.sample, replace=False))],
                        dtype=np.int16)
    weights = json.loads(Path(args.weights).read_text(encoding="utf-8")) if Path(args.weights).is_file() else None
    result = {"start": args.start, "end": len(draws), "sample": args.sample, "variants": {}}
    for name, wjson in (("unweighted", None), ("weighted", weights)):
        from src.core.extremeness_threshold_selector import weights_available_at
        if name == "weighted" and not weights_available_at(wjson, int(rows[args.start - 2][0])):
            result["weighted_skipped"] = "Missing or later tuning cutoff"
            continue
        kept = {k: [] for k in ks}
        for target in range(args.start, len(draws) + 1):
            scorer = _scorer(wjson)
            scorer.fit(draws[: target - 1])
            if wjson and getattr(scorer, "_feature_scale", None) is not None:
                scale = np.diag(scorer._feature_scale).astype(np.float32)
                scorer.cov_inv = (scale @ scorer.cov_inv @ scale).astype(np.float32)
            scores = scorer.score(np.vstack([sample, draws[target - 1: target]]))
            winner = scores[-1]
            # 동점 처리: 표본 중 winner보다 점수가 낮은 비율(=winner의 분위)로 판정
            rank_fraction = float(np.mean(scores[:-1] < winner) + 0.5 * np.mean(scores[:-1] == winner))
            for k in ks:
                kept[k].append(rank_fraction < k / TOTAL)
        table = []
        for k in ks:
            arr = np.array(kept[k], dtype=float)
            fraction = k / TOTAL
            lift = arr / fraction
            se = lift.std(ddof=1) / math.sqrt(len(lift))
            table.append({
                "K": k,
                "pool_percent": round(100 * fraction, 2),
                "retained": int(arr.sum()),
                "weeks": len(arr),
                "expected_if_random": round(fraction * len(arr), 1),
                "lift": round(float(lift.mean()), 3),
                "se": round(float(se), 3),
                "z": round(float((lift.mean() - 1) / se), 2) if se > 0 else None,
                "lift_last300": round(float(arr[-300:].mean() / fraction), 3),
            })
        result["variants"][name] = table
        print(f"[{name}]")
        print("   K        풀%    남은주/전체   무작위기대   1등배율 ± 오차    z    최근300주")
        for r in table:
            print(f"   {r['K']:>9,} {r['pool_percent']:5.1f}%  {r['retained']:>4}/{r['weeks']}  {r['expected_if_random']:>8}"
                  f"   {r['lift']:.3f} ± {r['se']:.3f}  {r['z']:+.2f}   {r['lift_last300']:.2f}", flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
