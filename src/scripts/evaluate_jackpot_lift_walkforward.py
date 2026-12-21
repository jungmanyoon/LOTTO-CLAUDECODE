"""제외 방식별 '1등 확률 배율'을 사전(walk-forward)으로 비교한다.

1등 확률 배율 = 같은 장수를 풀에서 고를 때 1등 확률이 전체 800만에서 무작위로 고를 때의 몇 배인가.
  회차 t마다 (당첨조합이 풀에 남았으면 1 / 풀 비율, 아니면 0)을 계산해 평균한다. 1.0 = 무작위와 같음.
모든 규칙은 회차 t 이전 자료만으로 만든다. 풀 비율은 고정 균등 표본으로 추정한다.

비교 방식
  zero_all      현재 기본(0%): 과거 0회 값 + 연속 문맥(직전 1~4회 반복 후 다음 회차) 0회 조건
  zero_static   연속 문맥 조건을 빼고, 값 자체가 과거 0회인 것만
  zero_evidence zero_all 중 '0/n'의 95% 상한이 그 조건의 제거 비율보다 작은 것만(근거 강한 것만)
  rare_under    zero_static + 출현율 5% 이하이면서 당첨 비율이 800만 비율보다 낮은 값(개수형)

사용: python -m src.scripts.evaluate_jackpot_lift_walkforward --start 301 --sample 50000
"""

import argparse
import json
import math
from pathlib import Path
import sqlite3
import time

import numpy as np

from src.core.occurrence_exclusion_policy import SETTINGS, filter_occurrence_pool, learn_occurrence_exclusion
from src.core.occurrence_patterns import TEMPORAL_NAMES

TOTAL = math.comb(45, 6)
NAMES = ("zero_all", "zero_static", "zero_evidence", "rare_under")
RARE_PERCENT = 5.0


def _load(db_path):
    rows = sqlite3.connect(db_path).execute("select round, numbers, draw_date from lotto_numbers order by round").fetchall()
    return [(int(r), str(n).strip("[]").replace(" ", ""), str(d)) for r, n, d in rows]


def _sample(seed, size):
    from src.core.extremeness_scorer import ExtremenessScorer

    combos = ExtremenessScorer.all_combinations()
    index = np.sort(np.random.default_rng(seed).choice(len(combos), size=size, replace=False))
    return np.asarray(combos[index], dtype=np.int16)


def _with_rules(policy, rules):
    return {**policy, "rules": [{**rule, "id": i} for i, rule in enumerate(rules)]}


def _evidence_rules(policy, sample_diag, sample_size):
    """0/n 관측의 95% 상한(1-0.05^(1/n))이 그 조건의 제거 비율보다 작을 때만 남긴다."""
    raw = {r["id"]: r["raw_removed_count"] for r in sample_diag["rules"]}
    kept = []
    for rule in policy["rules"]:
        n = rule["training_opportunities"]
        if not rule["active_for_prediction"] or not n or rule["training_occurrences"]:
            continue
        if 1 - 0.05 ** (1 / n) < raw[rule["id"]] / sample_size:
            kept.append(rule)
    return kept


def _rare_under_rules(policy, combo_counts):
    extra = []
    for name, stats in policy["feature_statistics"].items():
        if stats["kind"] != "categorical" or name in TEMPORAL_NAMES or name not in combo_counts:
            continue
        observed = stats["observed_draws"]
        for item in stats["counts"]:
            value, count = item["value"], item["count"]
            share = combo_counts[name].get(int(value), 0) / TOTAL
            rate = count / observed
            if count and 100 * rate <= RARE_PERCENT and rate < share:
                extra.append(
                    {
                        "feature": name,
                        "family": stats["family"],
                        "kind": "rare_under",
                        "clauses": [{"feature": name, "op": "eq", "threshold": value}],
                        "active_for_prediction": True,
                        "training_occurrences": count,
                        "training_opportunities": observed,
                    }
                )
    return extra


def _evaluate(sample, winner, policy):
    kept, diag = filter_occurrence_pool(sample, policy)
    won, wdiag = filter_occurrence_pool(winner, policy)
    blame = [] if len(won) else sorted({r["family"] for r in wdiag["rules"] if r["raw_removed_count"]})
    return {"kept": bool(len(won)), "fraction": len(kept) / len(sample), "rules": len(policy["rules"]), "blame": blame}, diag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/lotto_numbers.db")
    parser.add_argument("--start", type=int, default=301)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--sample", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--counts-cache", default="cache/historical_filters/pattern_ledger")
    parser.add_argument("--output", default="reports/jackpot_lift")
    args = parser.parse_args()

    from src.core.pattern_ledger import static_value_counts

    rows = _load(args.db)
    end = args.end or rows[-1][0]
    sample = _sample(args.seed, args.sample)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records, combo_counts = [], None
    started = time.time()
    for target in range(args.start, end + 1):
        assert rows[target - 1][0] == target
        prior = rows[: target - 1]
        winner = np.asarray([[int(x) for x in rows[target - 1][1].split(",")]], dtype=np.int16)
        policy = learn_occurrence_exclusion(prior, dict(SETTINGS))
        policy.update({"fingerprint": "walk-forward", "train_until": target - 1})
        if combo_counts is None:
            names = [n for n, s in policy["feature_statistics"].items() if s["kind"] == "categorical" and n not in TEMPORAL_NAMES]
            combo_counts = static_value_counts(names, args.counts_cache)
        record = {"round": target}
        record["zero_all"], diag = _evaluate(sample, winner, policy)
        static = [r for r in policy["rules"] if r["kind"] != "repeat"]
        record["zero_static"], _ = _evaluate(sample, winner, _with_rules(policy, static))
        record["zero_evidence"], _ = _evaluate(sample, winner, _with_rules(policy, _evidence_rules(policy, diag, len(sample))))
        record["rare_under"], _ = _evaluate(sample, winner, _with_rules(policy, static + _rare_under_rules(policy, combo_counts)))
        records.append(record)
        if target % 50 == 0:
            print(f"{target} ({time.time() - started:.0f}s)", flush=True)
    summary = {"rounds": len(records), "start": args.start, "end": end, "sample": args.sample, "methods": {}}
    for name in NAMES:
        kept = np.array([r[name]["kept"] for r in records], dtype=float)
        fraction = np.array([r[name]["fraction"] for r in records])
        lift = kept / fraction
        summary["methods"][name] = {
            "jackpot_lift_mean": float(lift.mean()),
            "jackpot_lift_se": float(lift.std(ddof=1) / math.sqrt(len(lift))),
            "winner_lost": int((1 - kept).sum()),
            "expected_lost_if_random": float((1 - fraction).sum()),
            "mean_removed_percent": float(100 * (1 - fraction.mean())),
            "mean_rules": float(np.mean([r[name]["rules"] for r in records])),
        }
    (output / "records.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
