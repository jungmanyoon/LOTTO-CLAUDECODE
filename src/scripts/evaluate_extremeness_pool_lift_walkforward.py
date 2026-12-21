"""서버 운영 방식(극단성 풀 K개 유지)의 '1등 확률 배율'을 사전(walk-forward)으로 측정한다.

회차 t마다 t 이전 당첨번호로만 점수기를 맞추고, 고정 균등 표본의 점수 분위로 K개 경계를 추정한 뒤
그 회차 1등 조합이 풀 안(경계 이하)에 들었는지 본다. 1등 확률 배율 = 평균(남음 / 풀 비율).
1.0 = 800만에서 무작위로 고른 것과 같음.

가중치 두 가지를 함께 본다.
  unweighted: 기본 점수기(가중치 없음)
  weighted  : 첫 평가 회차 전에 튜닝을 마친 기록이 있는 가중치만 평가

사용: python -m src.scripts.evaluate_extremeness_pool_lift_walkforward --db <당첨DB> --start 301
"""

import argparse
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from src.core.extremeness_scorer import ExtremenessScorer

TOTAL = math.comb(45, 6)


def _scorer(weights):
    if not weights:
        return ExtremenessScorer(None)
    bp = weights["best_params"]
    pw = {d: bp.get(f"pw_{d}", 1.0) for d in ExtremenessScorer.PENALTY_DIMS}
    scorer = ExtremenessScorer(None, alpha=bp.get("alpha", 0.5), penalty_weights=pw)
    scorer._feature_scale = np.array([bp.get(f"fw_{f}", 1.0) for f in ExtremenessScorer.CONTINUOUS_FEATURES], dtype=np.float32)
    return scorer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/lotto_numbers.db")
    parser.add_argument("--weights", default="configs/extremeness_weights.json")
    parser.add_argument("--k", type=int, default=1_500_000)
    parser.add_argument("--start", type=int, default=301)
    parser.add_argument("--sample", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--output", default="reports/jackpot_lift_20260927/extremeness_pool.json")
    args = parser.parse_args()

    rows = sqlite3.connect(args.db).execute("select round, numbers from lotto_numbers order by round").fetchall()
    draws = np.array([sorted(int(x) for x in str(n).strip("[]").replace(" ", "").split(",")) for _, n in rows], dtype=np.int16)
    rounds = [int(r) for r, _ in rows]
    if rounds != list(range(1, len(rounds) + 1)) or not 2 <= args.start < len(rows):
        parser.error("Need contiguous history with training data and at least two evaluation draws")
    combos = ExtremenessScorer.all_combinations()
    sample = np.asarray(combos[np.sort(np.random.default_rng(args.seed).choice(len(combos), args.sample, replace=False))], dtype=np.int16)
    fraction = args.k / TOTAL
    weights = json.loads(Path(args.weights).read_text(encoding="utf-8")) if Path(args.weights).is_file() else None
    result = {"k": args.k, "fraction": fraction, "start": args.start, "end": rounds[-1], "variants": {}}
    for name, wjson in (("unweighted", None), ("weighted", weights)):
        from src.core.extremeness_threshold_selector import weights_available_at
        if name == "weighted" and not weights_available_at(wjson, args.start - 1):
            result["weighted_skipped"] = "Missing or later tuning cutoff"
            continue
        kept = []
        for target in range(args.start, rounds[-1] + 1):
            scorer = _scorer(wjson)
            scorer.fit(draws[: target - 1])
            if wjson and getattr(scorer, "_feature_scale", None) is not None:
                scale = np.diag(scorer._feature_scale).astype(np.float32)
                scorer.cov_inv = (scale @ scorer.cov_inv @ scale).astype(np.float32)
            scores = scorer.score(np.vstack([sample, draws[target - 1 : target]]))
            cutoff = np.quantile(scores[:-1], fraction)
            kept.append(bool(scores[-1] <= cutoff))
        kept = np.array(kept, dtype=float)
        lift = kept / fraction
        summary = {
            "rounds": len(kept),
            "retained": int(kept.sum()),
            "retained_rate": float(kept.mean()),
            "jackpot_lift_mean": float(lift.mean()),
            "jackpot_lift_se": float(lift.std(ddof=1) / math.sqrt(len(lift))),
            "per_round": kept.astype(int).tolist(),
        }
        for label, last in (("last_300", 300), ("last_100", 100), ("last_12", 12)):
            part = kept[-last:]
            summary[label] = {"retained": int(part.sum()), "rounds": len(part), "lift": float(part.mean() / fraction)}
        result["variants"][name] = summary
        print(
            f"{name}: {summary['retained']}/{len(kept)}회 남음 ({100*summary['retained_rate']:.1f}%, 풀 비율 {100*fraction:.1f}%)"
            f" -> 1등 확률 배율 {summary['jackpot_lift_mean']:.3f} ± {summary['jackpot_lift_se']:.3f}"
            f" | 최근300 {summary['last_300']['lift']:.2f} / 최근100 {summary['last_100']['lift']:.2f} / 최근12 {summary['last_12']['retained']}/12",
            flush=True,
        )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
