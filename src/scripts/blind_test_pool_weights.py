"""서버 풀 가중치 튜닝의 '시점을 여러 번 되돌린' 블라인드 테스트.

질문: 서버의 극단성 풀 가중치(PoolOptimizer가 고른 값)가 정말 1등 조합을 더 잘 품는가, 아니면
      가중치를 고를 때 본 과거 구간에만 맞춘 것인가?

방법 (미래 정보 차단)
  - 시점 c = 600, 700, ..., 1200 마다 c회까지의 당첨번호만으로 서버와 같은 방식으로 가중치를 새로 고른다.
    목적 = 분리도 AUC + 0.2*log(최근 150회 3분할 풀 포함 lift 하한) - 0.02*복잡도, TPE(seed 42), 시도 N회.
    (서버는 풀 경계를 800만 전수로 정하지만 여기서는 30만 표본 분위로 정한다: 속도용 근사)
  - 그다음 구간(c+1 ~ 다음 시점)을 채점한다. 채점 구간에서도 매주 그 전 당첨번호로만 점수기를 다시 맞춘다.
  - 같은 주에 가중치 없는 점수기도 채점해 짝지어 비교한다. 1등 확률 배율 = 평균(풀 안 / 풀 비율).

사용: python -m src.scripts.blind_test_pool_weights --db <당첨DB> --trials 100
"""

import argparse
import json
import math
from pathlib import Path
import sqlite3
import time

import numpy as np

from src.core.extremeness_scorer import ExtremenessScorer
from src.core.pool_optimizer import _auc

TOTAL = math.comb(45, 6)
FEATURES = ExtremenessScorer.CONTINUOUS_FEATURES
PENALTIES = ExtremenessScorer.PENALTY_DIMS


def _random_combos(n, seed):
    rng = np.random.RandomState(seed)
    out = set()
    while len(out) < n:
        out.add(tuple(sorted(rng.choice(np.arange(1, 46), 6, replace=False).tolist())))
    return np.array(sorted(out), dtype=np.int16)


def _build(params):
    if not params:
        return ExtremenessScorer(None)
    pw = {d: params.get(f"pw_{d}", 1.0) for d in PENALTIES}
    scorer = ExtremenessScorer(None, alpha=params.get("alpha", 0.5), penalty_weights=pw)
    scorer._feature_scale = np.array([params.get(f"fw_{f}", 1.0) for f in FEATURES], dtype=np.float32)
    return scorer


def _fit(params, train):
    scorer = _build(params)
    scorer.fit(train)
    scale = getattr(scorer, "_feature_scale", None)
    if params and scale is not None:
        s = np.diag(scale).astype(np.float32)
        scorer.cov_inv = (s @ scorer.cov_inv @ s).astype(np.float32)
    return scorer


def _objective(params, train, holdout, negatives, cut_sample, fraction, n_folds=3, exact_k=None):
    scorer = _fit(params, train)
    s_pos, s_neg = scorer.score(train), scorer.score(negatives)
    labels = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    auc = _auc(labels, np.concatenate([-s_pos, -s_neg]))
    if exact_k:
        # 서버와 똑같이 800만 전수 채점으로 K번째 점수를 경계로 쓴다
        all_scores = scorer.score(ExtremenessScorer.all_combinations())
        cutoff = ExtremenessScorer.cutoff_for_size(all_scores, exact_k)
    else:
        all_scores = scorer.score(cut_sample)
        cutoff = np.quantile(all_scores, fraction)
    pool_ratio = float((all_scores <= cutoff).mean())
    lifts = [float((scorer.score(f) <= cutoff).mean()) / pool_ratio for f in np.array_split(holdout, n_folds) if len(f)]
    logs = np.log(np.array(lifts) + 1e-9)
    lift_lcb = float(np.exp(logs.mean() - 1.64 * logs.std() / math.sqrt(len(logs))))
    fw = np.array([params.get(f"fw_{f}", 1.0) for f in FEATURES])
    pw = np.array([params.get(f"pw_{d}", 1.0) for d in PENALTIES])
    complexity = float(np.var(fw) + np.var(pw))
    return auc + 0.2 * math.log(max(lift_lcb, 1e-3)) - 0.02 * complexity, lift_lcb


def tune(draws, cutoff, trials, negatives, cut_sample, fraction, holdout=150, exact_k=None):
    import optuna
    from optuna.samplers import TPESampler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train, hold = draws[: cutoff - holdout], draws[cutoff - holdout: cutoff]

    def objective(trial):
        params = {"alpha": trial.suggest_float("alpha", 0.1, 2.0)}
        for f in FEATURES:
            params[f"fw_{f}"] = trial.suggest_float(f"fw_{f}", 0.2, 3.0)
        for d in PENALTIES:
            params[f"pw_{d}"] = trial.suggest_float(f"pw_{d}", 0.0, 3.0)
        value, lift_lcb = _objective(params, train, hold, negatives, cut_sample, fraction, exact_k=exact_k)
        trial.set_user_attr("lift_lcb", lift_lcb)
        return value

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=trials)
    return study.best_params, study.best_trial.user_attrs.get("lift_lcb")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/lotto_numbers.db")
    parser.add_argument("--k", type=int, default=1_500_000)
    parser.add_argument("--cutoffs", default="600,700,800,900,1000,1100,1200")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--eval-sample", type=int, default=100_000)
    parser.add_argument("--exact-margin", type=float, default=0.01,
                        help="표본 판정이 경계에서 이 비율 이내인 주는 800만 전수로 다시 판정(0이면 끔)")
    parser.add_argument("--exact-tuning", action="store_true", help="가중치 선택도 서버처럼 800만 전수 경계로")
    parser.add_argument("--output", default="reports/jackpot_lift_20260927/blind_pool_weights.json")
    args = parser.parse_args()

    rows = sqlite3.connect(args.db).execute("select round, numbers from lotto_numbers order by round").fetchall()
    draws = np.array([sorted(int(x) for x in str(n).strip("[]").replace(" ", "").split(",")) for _, n in rows],
                     dtype=np.int16)
    fraction = args.k / TOTAL
    negatives = _random_combos(200_000, 7)
    cut_sample = _random_combos(300_000, 11)
    combos = ExtremenessScorer.all_combinations()
    eval_sample = np.asarray(
        combos[np.sort(np.random.default_rng(20260927).choice(len(combos), args.eval_sample, replace=False))],
        dtype=np.int16)
    cutoffs = [int(c) for c in args.cutoffs.split(",")]
    blocks, started = [], time.time()
    all_combos = ExtremenessScorer.all_combinations()
    exact_checks = {"weeks_checked": 0, "flipped": 0}
    for i, c in enumerate(cutoffs):
        end = cutoffs[i + 1] if i + 1 < len(cutoffs) else len(draws)
        best, lift_lcb = tune(draws, c, args.trials, negatives, cut_sample, fraction,
                              exact_k=args.k if args.exact_tuning else None)
        kept = {"tuned": [], "unweighted": []}
        ranks = {"tuned": [], "unweighted": []}
        for t in range(c + 1, end + 1):
            for name, params in (("tuned", best), ("unweighted", None)):
                scorer = _fit(params, draws[: t - 1])
                scores = scorer.score(np.vstack([eval_sample, draws[t - 1: t]]))
                rank = float(np.mean(scores[:-1] < scores[-1]))
                inside = rank < fraction
                if args.exact_margin and abs(rank - fraction) < args.exact_margin:
                    # 경계 근처: 서버 풀과 똑같이 800만 전수 채점으로 다시 판정한다
                    exact_scores = scorer.score(all_combos)
                    exact_inside = int(np.count_nonzero(exact_scores < scores[-1])) < args.k
                    exact_checks["weeks_checked"] += 1
                    exact_checks["flipped"] += int(exact_inside != inside)
                    inside = exact_inside
                    rank = float(np.count_nonzero(exact_scores < scores[-1]) / len(exact_scores))
                kept[name].append(inside)
                ranks[name].append(round(rank, 6))
        block = {
            "cutoff": c, "rounds": [c + 1, end], "weeks": end - c,
            "tuned_in_pool": int(sum(kept["tuned"])), "unweighted_in_pool": int(sum(kept["unweighted"])),
            "expected_if_random": round(fraction * (end - c), 1), "tuning_lift_lcb": lift_lcb,
            "best_params": best,
            "tuned": [int(x) for x in kept["tuned"]], "unweighted": [int(x) for x in kept["unweighted"]],
            "tuned_rank": ranks["tuned"], "unweighted_rank": ranks["unweighted"],
        }
        blocks.append(block)
        print(f"시점 {c}회까지로 가중치 선택(튜닝 구간 lift하한 {lift_lcb:.2f}) -> {c + 1}~{end}회 블라인드 {end - c}주: "
              f"튜닝 가중치 {block['tuned_in_pool']}주 / 가중치 없음 {block['unweighted_in_pool']}주 / "
              f"무작위 기대 {block['expected_if_random']}주 | 전수 재판정 누적 {exact_checks['weeks_checked']}건 "
              f"(뒤집힘 {exact_checks['flipped']}) ({time.time() - started:.0f}초)", flush=True)
    tuned = np.array([x for b in blocks for x in b["tuned"]], dtype=float)
    plain = np.array([x for b in blocks for x in b["unweighted"]], dtype=float)
    n = len(tuned)
    diff = (tuned - plain) / fraction
    summary = {
        "weeks": n,
        "tuned": {"in_pool": int(tuned.sum()), "lift": float(tuned.mean() / fraction),
                  "se": float(tuned.std(ddof=1) / fraction / math.sqrt(n))},
        "unweighted": {"in_pool": int(plain.sum()), "lift": float(plain.mean() / fraction),
                       "se": float(plain.std(ddof=1) / fraction / math.sqrt(n))},
        "paired_difference": {"mean": float(diff.mean()), "se": float(diff.std(ddof=1) / math.sqrt(n))},
        "expected_if_random": fraction * n,
        "exact_checks": exact_checks,
        "tuning_boundary": "800만 전수" if args.exact_tuning else "30만 표본 분위",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"summary": summary, "blocks": blocks, "k": args.k,
                                             "trials": args.trials}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
