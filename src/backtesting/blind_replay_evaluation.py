"""Grade already frozen chronological predictions without fitting or choosing models."""

import json

import numpy as np

from src.backtesting.prediction_audit import audit_portfolios, theoretical_prize_probabilities
from src.core.historical_filter_policy import HistoricalFilterPolicy


STRATEGIES = ("prediction", "same_pool_uniform", "whole_space_uniform")


def _ticket_array(tickets):
    array = np.asarray(tickets)
    if (
        array.ndim < 2
        or array.shape[-1] != 6
        or not np.issubdtype(array.dtype, np.integer)
        or np.any((array < 1) | (array > 45))
        or np.any(np.diff(np.sort(array, axis=-1), axis=-1) == 0)
    ):
        raise ValueError("Tickets must have six distinct integer numbers in 1..45")
    return array


def _grade(tickets, draw):
    array = _ticket_array(tickets)
    matches = np.isin(array, draw["numbers"]).sum(axis=-1)
    bonus = np.any(array == draw["bonus_number"], axis=-1)
    ranks = np.zeros(matches.shape, dtype=int)
    ranks[matches == 3] = 5
    ranks[matches == 4] = 4
    ranks[matches == 5] = 3
    ranks[(matches == 5) & bonus] = 2
    ranks[matches == 6] = 1
    return matches, ranks


def _summary(matches, ranks):
    count = int(matches.size)
    return {
        "round_count": len(matches),
        "ticket_count": count,
        "rank_counts": {str(rank): int(np.count_nonzero(ranks == rank)) for rank in range(1, 6)},
        "any_prizes": int(np.count_nonzero(matches >= 3)),
        "fifth_prizes": int(np.count_nonzero(matches == 3)),
        "four_plus_prizes": int(np.count_nonzero(matches >= 4)),
        "winning_rounds": int(np.count_nonzero(np.any(matches >= 3, axis=1))),
        "any_prize_per100": float(100 * np.count_nonzero(matches >= 3) / count),
        "mean_best_match": float(np.max(matches, axis=1).mean()),
        "match_count_distribution": {str(k): int(np.count_nonzero(matches == k)) for k in range(7)},
    }


def evaluate_frozen_records(records, draws, simulations=20000, seed=20260905, baseline_root=None):
    """Evaluate complete records only; all decisions and RNG samples precede this call.

    Monte Carlo comparisons describe random ticket selection on these fixed draws,
    not uncertainty bounds on future forecasting accuracy. Predictive policies were
    designed retrospectively, so this is never an untouched prospective experiment.
    """
    if not records:
        raise ValueError("No frozen predictions supplied")
    records = sorted(records, key=lambda record: record["round"])
    rounds = [record["round"] for record in records]
    if len(set(rounds)) != len(rounds) or rounds != list(range(rounds[0], rounds[-1] + 1)):
        raise ValueError("Evaluation rounds must be distinct and consecutive")
    by_round = {draw["round"]: draw for draw in draws}
    if len(by_round) != len(draws):
        raise ValueError("Duplicate draw labels")
    details, portfolios = [], []
    all_matches = {name: [] for name in STRATEGIES}
    all_ranks = {name: [] for name in STRATEGIES}
    monte_carlo = {}
    ticket_count = len(records[0]["predictions"])
    repetitions = None
    policy_engine = HistoricalFilterPolicy(None)
    for record in records:
        number = record["round"]
        if not record.get("complete") or record["train_until"] != number - 1:
            raise ValueError("Each record must be complete and trained before its target draw")
        policy = record["policy"]
        if policy["train_until"] != number - 1:
            raise ValueError("Policy cutoff differs from frozen prediction cutoff")
        draw = by_round[number]
        _ticket_array([draw["numbers"]])
        bonus = draw["bonus_number"]
        if isinstance(bonus, bool) or not isinstance(bonus, int) or not 1 <= bonus <= 45 or bonus in draw["numbers"]:
            raise ValueError("Invalid bonus label")
        per_round = {
            "round": number,
            "draw_date": draw["draw_date"],
            "winning_numbers": draw["numbers"],
            "bonus_number": bonus,
            "train_until": record["train_until"],
            "pool_count": record["pool_count"],
            "active_rule_count": sum(rule.get("active_for_prediction", True) for rule in policy["rules"]),
            "selected_rule_count": len(policy["rules"]),
            "strategies": {},
        }
        for name in STRATEGIES:
            tickets = record["predictions"] if name == "prediction" else record["baselines"][name]
            if len(tickets) != ticket_count or len({tuple(sorted(t)) for t in tickets}) != ticket_count:
                raise ValueError("Every strategy must issue the same number of distinct tickets")
            matches, ranks = _grade(tickets, draw)
            if matches.ndim != 1:
                raise ValueError("One ticket batch is required for each strategy")
            all_matches[name].append(matches)
            all_ranks[name].append(ranks)
            per_round["strategies"][name] = {
                "tickets": tickets,
                "matches": matches.tolist(),
                "ranks": ranks.tolist(),
                "best_match": int(matches.max()),
                "any_prizes": int(np.count_nonzero(matches >= 3)),
            }
        external = None
        artifact = record.get("baseline_artifact")
        if (ticket_count > 7 or record.get("schema_version") == 2) and (not isinstance(artifact, dict) or not artifact):
            raise ValueError("Large replay records require a frozen external baseline artifact")
        if artifact:
            from src.backtesting.replay_baselines import load_baseline_artifact

            if baseline_root is None:
                raise ValueError("External baselines require the frozen replay directory")
            external = load_baseline_artifact(baseline_root, record["baseline_artifact"])
        for name in STRATEGIES[1:]:
            batches = _ticket_array((external if external is not None else record["baselines"])[name + "_replicates"])
            if batches.ndim != 3 or batches.shape[1] != ticket_count:
                raise ValueError("Monte Carlo batches must use the same ticket budget")
            if repetitions is None:
                repetitions = len(batches)
            if not repetitions or len(batches) != repetitions:
                raise ValueError("All rounds and baselines need the same positive replicate count")
            if external is None:
                for batch in batches:
                    if len({tuple(sorted(ticket)) for ticket in batch}) != ticket_count:
                        raise ValueError("A Monte Carlo batch contains duplicate tickets")
            matched, _ = _grade(batches, draw)
            statistics = {
                "any_prizes": (matched >= 3).sum(axis=1),
                "fifth_prizes": (matched == 3).sum(axis=1),
                "four_plus_prizes": (matched >= 4).sum(axis=1),
                "winning_rounds": (matched >= 3).any(axis=1).astype(int),
                "mean_best_match": matched.max(axis=1),
            }
            if name not in monte_carlo:
                monte_carlo[name] = statistics
            else:
                for metric, values in statistics.items():
                    monte_carlo[name][metric] += values
        surviving, _ = policy_engine.filter_pool(np.array([draw["numbers"]], dtype=np.int16), policy)
        per_round["winning_combination_retained"] = bool(len(surviving))
        details.append(per_round)
        portfolios.append(
            {
                "round": number,
                "tickets": record["predictions"],
                "winning_numbers": draw["numbers"],
                "bonus_number": bonus,
            }
        )
    summaries = {name: _summary(np.array(all_matches[name]), np.array(all_ranks[name])) for name in STRATEGIES}
    random_reference = {}
    for name, metrics in monte_carlo.items():
        random_reference[name] = {}
        for metric, values in metrics.items():
            if metric == "mean_best_match":
                # Add integer maxima first so tied means stay exactly tied in the tail comparison.
                values = values / len(records)
            observed = summaries["prediction"][metric]
            random_reference[name][metric] = {
                "replicates": repetitions,
                "mean": float(values.mean()),
                "random_selection_95pct_interval": np.quantile(values, [0.025, 0.975]).tolist(),
                "prediction_observed": observed,
                "upper_tail_fraction": float((1 + np.count_nonzero(values >= observed)) / (repetitions + 1)),
            }
    return {
        "scope": "retrospective per-round input-blind replay, fixed default weights, no external ML artifacts",
        "round_start": rounds[0],
        "round_end": rounds[-1],
        "round_count": len(records),
        "tickets_per_round": ticket_count,
        "strategies": summaries,
        "random_selection_reference": random_reference,
        "filter_preservation": {
            "retained": sum(item["winning_combination_retained"] for item in details),
            "total": len(records),
            "excluded_rounds": [item["round"] for item in details if not item["winning_combination_retained"]],
            "mean_pool_fraction": float(np.mean([item["pool_count"] / 8145060 for item in details])),
        },
        "uniform_theory": theoretical_prize_probabilities(),
        "fixed_portfolio_random_draw_diagnostic": audit_portfolios(portfolios, simulations=simulations, seed=seed),
        "rounds": details,
        "limitations": [
            "This historical data informed earlier program design; this is not untouched prospective validation.",
            "Learned optimizer weights lack a training cutoff and were excluded, "
            "as were current external ML artifacts.",
            "Later rounds legitimately train on previously completed evaluation rounds.",
            "Random-selection intervals are benchmark distributions, not confidence intervals for future accuracy.",
            "No algorithm, thresholds, seed, or reporting window was chosen after grading this experiment.",
        ],
    }


def write_evaluation_report(result, output_dir):
    """Save machine-readable results and an inspectable per-round Korean report."""
    from pathlib import Path
    import csv

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = result["strategies"]
    lines = [
        f"# 최근 {result['round_count']}회 블라인드 재현 검사",
        "",
        f"평가 구간: {result['round_start']}~{result['round_end']}회. 회차당 {result['tickets_per_round']}게임.",
        "각 회차 이전 자료만으로 필터와 분포를 다시 학습하고, 전체 예측을 저장한 뒤 당첨번호와 대조했다.",
        "학습 시점이 불명확한 최적화 가중치와 현재 ML 모델은 제외한 고정 기본 가중치 검사다.",
        "",
        "| 방식 | 게임 수 | 5등 | 4등 | 3등 이상 | 당첨 게임 | 당첨 회차 | 회차별 최고 일치 평균 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"prediction": "이력 필터 예측", "same_pool_uniform": "같은 풀 무작위", "whole_space_uniform": "전체 무작위"}
    for name in STRATEGIES:
        item = summary[name]
        ranks = item["rank_counts"]
        upper = sum(ranks[str(k)] for k in range(1, 4))
        lines.append(
            f"| {labels[name]} | {item['ticket_count']} | {ranks['5']} | {ranks['4']} | {upper} | "
            f"{item['any_prizes']} | {item['winning_rounds']} | {item['mean_best_match']:.3f} |"
        )
    lines += ["", "## 무작위 선택 반복 비교", ""]
    for name, metrics in result["random_selection_reference"].items():
        item = metrics["any_prizes"]
        low, high = item["random_selection_95pct_interval"]
        lines.append(
            f"- {labels[name]} {item['replicates']:,}회 반복: 당첨 게임 평균 {item['mean']:.3f}개, "
            f"95% 기준 범위 {low:g}~{high:g}개. 프로그램 관측값 이상인 비율 {item['upper_tail_fraction']:.4f}."
        )
    kept = result["filter_preservation"]
    lines += [
        "",
        f"실제 당첨조합은 {kept['total']}회 중 {kept['retained']}회 필터를 통과했다. "
        f"제외 회차: {kept['excluded_rounds'] or '없음'}. 평균 후보 풀 비율은 {100 * kept['mean_pool_fraction']:.3f}%다.",
        "",
        "## 회차별 대조",
        "",
        f"| 회차 | 당첨번호 + 보너스 | 예측 {result['tickets_per_round']}게임의 일치 분포 | 예측 당첨 수 | 같은 풀 / 전체 무작위 당첨 수 |",
        "|---:|---|---|---:|---:|",
    ]
    with (output / "ticket_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["round", "draw_date", "strategy", "ticket_index", "numbers", "matches", "rank", "winning_numbers", "bonus"]
        )
        for row in result["rounds"]:
            choices = row["strategies"]
            winning = ",".join(map(str, row["winning_numbers"]))
            if result["tickets_per_round"] > 7:
                hits = np.asarray(choices["prediction"]["matches"])
                match_description = ", ".join(f"{k}개: {int((hits == k).sum())}장" for k in range(7))
            else:
                match_description = ", ".join(map(str, choices["prediction"]["matches"]))
            lines.append(
                f"| {row['round']} | {winning} + {row['bonus_number']} | "
                f"{match_description} | {choices['prediction']['any_prizes']} | "
                f"{choices['same_pool_uniform']['any_prizes']} / {choices['whole_space_uniform']['any_prizes']} |"
            )
            for name, batch in choices.items():
                for i, (ticket, matched, rank) in enumerate(zip(batch["tickets"], batch["matches"], batch["ranks"]), 1):
                    writer.writerow(
                        [
                            row["round"],
                            row["draw_date"],
                            name,
                            i,
                            ",".join(map(str, ticket)),
                            matched,
                            rank or "",
                            winning,
                            row["bonus_number"],
                        ]
                    )
    lines += [
        "",
        "## 해석 범위",
        "",
        "프로그램 설계에는 이전에 전체 이력을 살펴본 영향이 있다. 이번 검사는 회차별 입력을 가린 과거 재현이며, 미관측 미래 성능의 증명이 아니다.",
        "무작위 기준 범위는 고정된 평가 회차에서 무작위 번호 선택을 반복한 분포다. 미래 적중률의 신뢰구간이 아니다.",
        "뒤 회차는 이미 완료된 앞 회차를 학습에 포함한다. 평가 결과를 보고 조건·시드·기간을 바꾸지 않았다.",
        "회차 수가 작으므로 단기 당첨 수의 차이만으로 우열을 확정할 수 없다.",
        "",
        "전체 조합별 대조는 [CSV](ticket_results.csv), 상세 통계와 회차별 자료는 [JSON](evaluation.json)에 있다.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
