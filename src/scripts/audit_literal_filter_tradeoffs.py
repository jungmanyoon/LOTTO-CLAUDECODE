"""Report exact literal-filter unions and a time-separated Pareto comparison.

Run only after the two independently validated report builders have completed.
Selection has no implicit zero-occurrence baseline or percentage loss ceiling.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from src.core.literal_filter_tradeoffs import (
    LiteralPolicy,
    enumerate_policies,
    frontier_representatives,
    pareto_frontier,
    summarize_policies,
)


DEFAULT_OUTPUT = Path("reports/literal_filter_tradeoffs_20260906")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()}
            )


def label(row):
    parts = []
    if row["match_ge"] is not None:
        parts.append(f"매치≥{row['match_ge']}")
    if row["run_ge"] is not None:
        parts.append(f"연속수≥{row['run_ge']}")
    if row["odd_values"]:
        parts.append("홀수 " + "/".join(map(str, row["odd_values"])) + "개")
    return " + ".join(parts) or "제외 없음"


def main(output=DEFAULT_OUTPUT):
    output = Path(output)
    hist_path, cases_path = output / "joint_histogram.json", output / "historical_cases.json"
    watched = {
        str(path): digest(path)
        for path in (hist_path, cases_path, Path(__file__), Path("src/core/literal_filter_tradeoffs.py"))
    }
    histogram = json.loads(hist_path.read_text(encoding="utf-8"))
    historical = json.loads(cases_path.read_text(encoding="utf-8"))
    if histogram.get("complete") is not True or historical.get("status") != "INDEPENDENT_RECALCULATION_PASS":
        raise ValueError("Validated complete histogram and historical cases are required")
    if (
        histogram["canonical_history_sha256"] != historical["history_sha256"]
        or histogram["source_snapshot_sha256"] != historical["snapshot_sha256"]
    ):
        raise ValueError("Histogram and historical labels have different provenance")
    if histogram["train_until"] != 1236 or histogram["calibration_history_until"] != 1036:
        raise ValueError("This report requires the fixed 1236/1036 contexts")
    rows = historical["rows"]
    if [row["round"] for row in rows] != list(range(1, 1237)):
        raise ValueError("Expected every historical draw from 1 through 1236")
    policies = enumerate_policies()
    calibration = [row for row in rows if 837 <= row["round"] <= 1036]
    manifest = {
        "scope": "Exhaustive 2048 literal policies: match off/ge6/ge5/ge4; run off/ge6/ge5/ge4; 128 odd subsets",
        "implicit_filters": [],
        "loss_ceiling": None,
        "selection": "All Pareto-optimal candidate-removal versus union-of-winner-loss tradeoffs",
        "calibration_history": [1, 1036],
        "calibration_scoring_draws": [837, 1036],
        "evaluation_draws": [1037, 1236],
        "current_descriptive_context": {"history": [1, 1236], "prediction_round": 1237},
        "interpretation": "Retrospective chronological comparison; these outcomes have been seen in prior work",
        "input_source_sha256": watched,
    }
    write_json(output / "manifest.json", manifest)
    # Freeze choices before passing any post-1036 rows to policy scoring.
    training_scores = summarize_policies(histogram["calibration_joint_histogram"], calibration, policies)
    selected = frontier_representatives(training_scores)
    write_csv(output / "calibration_2048_policies.csv", training_scores)
    write_json(output / "calibration_pareto_all_ties.json", pareto_frontier(training_scores))
    write_json(
        output / "training_selected.json",
        {
            "manifest_sha256": digest(output / "manifest.json"),
            "policies": selected,
            "training_policies_evaluated": len(training_scores),
        },
    )
    evaluation_rows = [row for row in rows if 1037 <= row["round"] <= 1236]
    validation = summarize_policies(histogram["joint_histogram"], evaluation_rows, policies)
    validation_map = {row["id"]: row for row in validation}
    checked = [
        {
            **row,
            "evaluation_draws": 200,
            "evaluation_winner_lost": validation_map[row["id"]]["winner_lost"],
            "evaluation_lost_rounds": validation_map[row["id"]]["lost_rounds"],
            "current_candidate_removed": validation_map[row["id"]]["candidate_removed"],
        }
        for row in selected
    ]
    current = summarize_policies(histogram["joint_histogram"], rows, policies)
    current_map = {row["id"]: row for row in current}
    literal = []
    for row in current:
        if row["odd_bits"]:
            continue
        match = current_map[LiteralPolicy(row["match_ge"]).identifier]
        run = current_map[LiteralPolicy(None, row["run_ge"]).identifier]
        literal.append(
            {
                **row,
                "overlap_removed": match["candidate_removed"] + run["candidate_removed"] - row["candidate_removed"],
                "overlap_lost_rounds": sorted(set(match["lost_rounds"]) & set(run["lost_rounds"])),
                "recent_200_winner_lost": validation_map[row["id"]]["winner_lost"],
            }
        )
    if any(digest(path) != expected for path, expected in watched.items()):
        raise RuntimeError("Input or source changed during report calculation")
    result = {
        "complete": True,
        "manifest_sha256": digest(output / "manifest.json"),
        "training_selected_sha256": digest(output / "training_selected.json"),
        "policies_evaluated": len(policies),
        "literal_match_run": literal,
        "current_frontier": frontier_representatives(current),
        "chronological_frontier": checked,
        "integrity_verified": True,
        "limitations": [
            "Only the explicitly enumerated three families are jointly optimized here",
            "Other catalog conditions are independently counted, not jointly optimized in this frontier",
            "No unobserved future result or AI ticket-ranking advantage is established",
        ],
    }
    write_json(output / "tradeoffs.json", result)
    write_csv(output / "all_2048_policies.csv", current)
    write_csv(output / "match_run_16_policies.csv", literal)
    write_csv(output / "chronological_frontier.csv", checked)
    write_csv(output / "current_frontier.csv", result["current_frontier"])
    lines = [
        "# 조건별 정확한 제외와 당첨조합 손실",
        "",
        "고정 기준은 1~1236회 이력, 다음 1237회 예측입니다. 원본에 있는 이후 3회는 사용하지 않았습니다. " "8,145,060개 전체를 집계했고 기타 미출현 필터를 자동 적용하지 않았습니다.",
        "",
        "연속수는 한 조합 안에서 12·13·14·15처럼 이어지는 숫자의 최장 개수입니다. " "회차 간 반복이나 인접쌍 총수와 다릅니다. 매치는 해당 회차보다 이전 이력만 대조한 최대값입니다.",
        "",
        "## 매치와 연속수의 16가지 조합",
        "",
        "‘이상’ 조건이므로 매치5는 5개 및 6개 일치를 함께 제외합니다. "
        "합집합으로 제거해 중복을 한 번만 셉니다. 역사 손실률 분모는 전체 1236회입니다. "
        "첫 회차는 이전 이력이 없어 매치 조건으로 제외되지 않습니다.",
        "",
        "| 제외 조건 | 정확한 제외 | 중복 제거 | 남음 | 역사 손실 | 손실률 | 최근200회 손실 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in literal:
        lines.append(
            f"| {label(row)} | {row['candidate_removed']:,} | {row['overlap_removed']:,} | "
            f"{row['candidate_remaining']:,} | {row['winner_lost']}/1236 | "
            f"{row['winner_lost_percent']:.4f}% | {row['recent_200_winner_lost']}/200 |"
        )
    lines += [
        "",
        "모든 실제 제외 회차는 [16조건 CSV](match_run_16_policies.csv), "
        "번호와 과거 일치 상대 회차는 [역사 사례](HISTORICAL_CASES.md) 및 "
        "[전체 사례 JSON](historical_cases.json)에 있습니다.",
        "",
        "## 손실 건수별 최대로 줄이는 조건 찾기",
        "",
        "매치 4선택 × 연속수 4선택 × 홀수 개수 제외 부분집합 128개, **2,048개를 모두 비교**했습니다. "
        "손실을 임의의 공통 %로 고정하지 않고, 다른 설정보다 당첨조합을 더 잃으면서 후보도 덜 줄이는 "
        "설정을 제거했습니다. 아래는 837~1036회 200회의 손실과 1036회 시점 후보 제거량만으로 고른 경계입니다. "
        "최근 1037~1236회 결과는 선택 후에 평가했습니다. 동률은 조건 수가 적은 대표를 표시합니다.",
        "",
        "| 선택한 제외 조건 | 선택 시점 제외 | 선택200회 손실 | 이후200회 손실 |",
        "|---|---:|---:|---:|",
    ]
    for row in checked:
        lines.append(
            f"| {label(row)} | {row['candidate_removed']:,} | {row['winner_lost']}/200 | "
            f"{row['evaluation_winner_lost']}/200 |"
        )
    lines += [
        "",
        "이는 명시한 2,048개 안에서 손실과 제거량을 비교한 최적 경계입니다. "
        "허용할 손실을 정하지 않으면 하나의 최적 설정은 정해지지 않습니다. "
        "이미 이전 작업에서 본 과거 결과이므로 새 미래 블라인드 검증이나 당첨확률 상승의 증거로 해석하지 않습니다. "
        "매치 필터의 후보 제외량은 이력이 늘면서 변하므로 선택 시점과 현재 시점을 혼동하지 않습니다.",
        "",
        "[2048개 전체 결과](all_2048_policies.csv) · [현재 이력 전체의 경계](current_frontier.csv) · "
        "[선택 후 최근200회 결과](chronological_frontier.csv) · [선택 고정 기록](training_selected.json) · "
        "[보정2048개 전체](calibration_2048_policies.csv) · [보정 최적경계의 모든 동률](calibration_pareto_all_ties.json)",
        "",
        "## 다른 패턴도 조건별 전수 집계",
        "",
        "기존 전체 조건과 명시적 연속수 조건의 단독 제거 수는 "
        "[전체 조건 CSV](all_conditions_exact.csv) 및 [전체 조건 JSON](all_conditions_exact.json)으로 제공합니다. "
        "각 행에는 조건 정의, 과거 발생 횟수와 기회 수, 현재 문맥 활성 여부, 전수 제외 수가 포함됩니다. "
        "과거 발생률은 미래 손실 확률이 아닙니다. 이 목록 전체의 모든 부분집합까지 최적화했다는 뜻도 아닙니다.",
        "",
        "[필터 정의와 이전 탐색에서 빠진 선택지](catalog_inventory.md)",
        "",
        "추가로 기존 피처에는 있으나 카탈로그에서 빠진 **개별 번호의 회차 연속 출현**도 "
        "[번호별 연속 출현 조사](number_streak_cases.md)에서 조건별 역사 손실과 현재 전수 제거량을 비교합니다.",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "complete": True,
                "policies": len(policies),
                "current_frontier": len(result["current_frontier"]),
                "chronological_frontier": len(checked),
                "literal_policies": len(literal),
            },
            ensure_ascii=False,
        )
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)
