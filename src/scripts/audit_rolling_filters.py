"""Compare recent-window filters and select each family's validated windows.

All feature histories remain causal and complete. Calibration occurrence counts
use recent windows; individual family/window strategies must preserve each of
the preceding 30 actual winners before joining the adaptive exclusion union.
"""

import argparse
import gzip
import json
import logging
from pathlib import Path
import time

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.rolling_zero_loss_policy import calibrate_windows
from src.core.zero_loss_filter_policy import contributions, select_zero_loss
from src.scripts import audit_zero_loss_filters as audit
from src.scripts import compare_all_filters as source


OUTPUT = audit.OUTPUT / "rolling"
WINDOWS = (30, 60, 90, 120, 200)
VALIDATION = 30
BUDGET = 1000
LOGGER = logging.getLogger(__name__)


def write_gzip(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
            compressed.write(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def read_gzip(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def build_options(frame, policies, family_names):
    """Compile every chosen condition once; preserve per-window evidence."""
    unique = {}
    for policy in policies.values():
        for clause in policy["clauses"]:
            unique[clause["id"]] = clause
    clauses = [unique[key] for key in sorted(unique)]
    lookup = {row["id"]: index for index, row in enumerate(clauses)}
    packed = catalog_api.masks(frame, clauses)
    width = (len(frame["candidates"]) + 7) // 8
    raw, options = {}, []
    for window, policy in policies.items():
        raw[window] = audit.union(packed[[lookup[row["id"]] for row in policy["clauses"]]], width)
        for family in family_names:
            selected = [row for row in policy["clauses"] if family in row["source_families"]]
            indices = [lookup[row["id"]] for row in selected]
            options.append(
                {
                    "window": window,
                    "family": family,
                    "condition_ids": [row["id"] for row in selected],
                    "mask": audit.union(packed[indices], width),
                }
            )
    return clauses, packed, raw, options


def select_individual(options, previous, sample_size):
    """Take all individually validated family/window unions if budget permits.

    A family/window option has a chronological zero-loss trace in the SAME 30
    preceding draws. Their union also preserves those traces. If the current
    sampled pool cannot supply 1000 tickets, greedy feasible additions are
    explicitly marked as a heuristic, not an exact optimum.
    """
    if len(previous) != VALIDATION:
        raise ValueError("Exactly 30 earlier validation records are required")
    eligible = []
    decisions = []
    for option in options:
        key = f"{option['window']}:{option['family']}"
        losses = [row["round"] for row in previous if row["family_lost"][key]]
        record = {
            "window": option["window"],
            "family": option["family"],
            "validation_loss_rounds": losses,
            "validation_draws": VALIDATION,
            "current_conditions": len(option["condition_ids"]),
            "chosen": False,
            "eligible": not losses and bool(option["condition_ids"]),
        }
        decisions.append(record)
        if record["eligible"]:
            eligible.append(len(decisions) - 1)
    width = (sample_size + 7) // 8
    joint = audit.union(np.asarray([options[index]["mask"] for index in eligible], dtype=np.uint8), width)
    constrained = sample_size - audit.count(joint) < BUDGET
    if not constrained:
        selected = eligible
    else:
        selected, joint = [], np.zeros(width, dtype=np.uint8)
        remaining = list(eligible)
        while remaining:
            feasible = [
                (audit.count(options[index]["mask"] & ~joint), index)
                for index in remaining
                if sample_size - audit.count(joint | options[index]["mask"]) >= BUDGET
            ]
            if not feasible:
                break
            _, best = max(feasible, key=lambda item: (item[0], -item[1]))
            joint |= options[best]["mask"]
            selected.append(best)
            remaining.remove(best)
    for index in selected:
        decisions[index]["chosen"] = True
    ids = sorted({identifier for index in selected for identifier in options[index]["condition_ids"]})
    return {
        "condition_ids": ids,
        "decisions": decisions,
        "mask": joint,
        "budget_constraint_active": constrained,
        "optimality": "Greedy feasible additions; not a global optimum"
        if constrained
        else "Exact maximal OR within all family/window options having zero prior-30 chronological losses",
    }


def source_freeze(output):
    directory, records, watched = audit.inputs("rolling", Path(output).parent)
    if directory.resolve() != Path(output).resolve():
        raise ValueError("Output folder must be named rolling")
    for path in (Path(__file__), audit.ROOT / "src/core/rolling_zero_loss_policy.py"):
        watched[str(path.resolve())] = audit.digest(path)
    return directory, records, watched


def run(output=OUTPUT):
    started = time.perf_counter()
    directory, records, watched = source_freeze(output)
    frames = source.Frames(audit.SOURCE_RUN, records)
    plan = {
        "interpretation": "Retrospective causal replay on previously inspected data; no fresh-blind claim",
        "reference_history": "All strict prior draws, including full-history match and prior run context",
        "calibration_windows": list(WINDOWS),
        "validation_draws": VALIDATION,
        "warmup_rounds": [1117, 1146],
        "evaluation_rounds": [1147, 1236],
        "selection": "Every family independently: union ALL window options with no loss in preceding30 predictions",
        "within_window": "All discrete conditions with zero observed losses and positive opportunities in that window",
        "common_percentage_grid": None,
        "implicit_exclusions": [],
        "budget": BUDGET,
        "sample_size": 30000,
        "budget_guard": "Greedy maximal feasible additions only if full eligible union leaves fewer than1000 samples",
        "ranking": "Eight frozen causal ranks for adaptive policy; uniform for all five fixed-window controls",
        "phase_order": "Write and hash each target's policies and tickets BEFORE reading its winning outcome",
        "production_changes": False,
        "watched_sha256": watched,
    }
    audit.write(directory / "plan.json", plan)
    previous, evaluated, issuance, failures = [], [], [], []
    for number in range(1117, 1238):
        history = frames.prior(number)
        catalog = catalog_api.build_catalog(history, round_num=number)
        calibrated = calibrate_windows(catalog, history, WINDOWS)
        policies = {window: select_zero_loss(item) for window, item in calibrated.items()}
        for window, policy in policies.items():
            policy["calibration_window"] = calibrated[window]["calibration_window"]
            policy["reference_history_count"] = calibrated[window]["reference_history_count"]
        # The next target has no used outcome. Reuse the same frozen random
        # candidate sample as a deterministic reference, recomputing ALL features.
        if number == 1237:
            frame = audit.prepare(frames.frame(1236)["candidates"], history)
        else:
            frame = frames.frame(number)
        family_names = [row["source_family"] for row in catalog["family_ledger"]]
        clauses, packed, raw, options = build_options(frame, policies, family_names)
        selection = None
        if number >= 1147:
            validation = previous[-VALIDATION:]
            if [row["round"] for row in validation] != list(range(number - VALIDATION, number)):
                raise RuntimeError("Adaptive selection references a missing or target/future draw")
            selection = select_individual(options, validation, len(frame["candidates"]))
            selection["validation_rounds"] = [number - VALIDATION, number - 1]
        path = directory / "policies" / f"{number}.json.gz"
        policy_record = {
            "round": number,
            "train_until": number - 1,
            "catalog_counts": catalog["counts"],
            "reference_history_sha256": catalog["history_sha256"],
            "window_policies": policies,
            "adaptive": {key: value for key, value in selection.items() if key != "mask"} if selection else None,
            "sample_removed": {str(window): audit.count(mask) for window, mask in raw.items()},
            "adaptive_sample_removed": audit.count(selection["mask"]) if selection else None,
            "all_family_names": family_names,
        }
        write_gzip(path, policy_record)
        if number == 1237:
            audit.write(
                directory / "current_selection.json",
                {
                    "round": number,
                    "policy_sha256": audit.digest(path),
                    "adaptive": policy_record["adaptive"],
                    "sample_removed": policy_record["sample_removed"],
                    "adaptive_sample_removed": policy_record["adaptive_sample_removed"],
                    "target_outcome_used": False,
                },
            )
            break
        arrays = {}
        for window, rejected in raw.items():
            allowed = ~np.unpackbits(rejected, bitorder="little", count=30000).astype(bool)
            order = frame["orders"]["uniform"]
            arrays[f"window_{window}"] = order[allowed[order]][:BUDGET].astype(np.int32)
        if selection:
            allowed = ~np.unpackbits(selection["mask"], bitorder="little", count=30000).astype(bool)
            for mode in source.MODES:
                order = frame["orders"][mode]
                arrays[f"adaptive_{mode}"] = order[allowed[order]][:BUDGET].astype(np.int32)
            arrays["uniform_full"] = frame["orders"]["uniform"][:BUDGET].astype(np.int32)
        issued_path = directory / "issued" / f"{number}.npz"
        issued_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(issued_path, **arrays)
        frozen = {
            "round": number,
            "train_until": number - 1,
            "policy_sha256": audit.digest(path),
            "issued_sha256": audit.digest(issued_path),
            "target_graded": False,
            "sample_removed": policy_record["sample_removed"],
            "adaptive_sample_removed": policy_record["adaptive_sample_removed"],
            "budget_constraint_active": selection["budget_constraint_active"] if selection else None,
        }
        audit.write(issued_path.with_suffix(".json"), frozen)
        issuance.append(frozen)
        # Only after the target's issuance becomes immutable may its label enter
        # the historical log used by the NEXT prediction.
        winner = frames.winner(number)
        lost = catalog_api.masks(winner, clauses, packed=False)[:, 0]
        lost_ids = {row["id"] for row, value in zip(clauses, lost) if value}
        family_lost = {
            f"{option['window']}:{option['family']}": bool(lost_ids.intersection(option["condition_ids"]))
            for option in options
        }
        previous.append({"round": number, "family_lost": family_lost})
        if number >= 1147:
            frames.label(frame)
            retained = not bool(lost_ids.intersection(selection["condition_ids"]))
            if not retained:
                failed_ids = lost_ids.intersection(selection["condition_ids"])
                failures.append(
                    {
                        "round": number,
                        "numbers": winner["candidates"][0].tolist(),
                        "causes": [row for row in clauses if row["id"] in failed_ids],
                    }
                )
            for arm, indices in arrays.items():
                if arm.startswith("window_"):
                    window = int(arm.split("_")[1])
                    keep = not bool(lost_ids.intersection(policies[window]["condition_ids"]))
                    removed = audit.count(raw[window])
                else:
                    keep = True if arm == "uniform_full" else retained
                    removed = 0 if arm == "uniform_full" else audit.count(selection["mask"])
                result = source.grade_indices(frame, indices, keep)
                result.update({"arm": arm, "sample_removed": removed, "sample_size": 30000})
                evaluated.append(result)
        if audit.digest(path) != frozen["policy_sha256"] or audit.digest(issued_path) != frozen["issued_sha256"]:
            raise RuntimeError("Issued policy or tickets changed during target evaluation")
        if (number - 1116) % 10 == 0:
            LOGGER.info("최근 구간·개별 필터 재현 %d/120 완료 (%.1f초)", number - 1116, time.perf_counter() - started)
    audit.check_frozen(watched)
    audit.write(directory / "issuance.json", {"complete": True, "draws": issuance})
    summaries = {
        arm: source.summarize([row for row in evaluated if row["arm"] == arm])
        for arm in sorted({row["arm"] for row in evaluated})
    }
    for arm, summary in summaries.items():
        rows = [row for row in evaluated if row["arm"] == arm]
        summary["mean_sample_removed_percent"] = 100 * sum(row["sample_removed"] for row in rows) / (30000 * len(rows))
        summary["loss_rounds"] = [row["round"] for row in rows if not row["winning_combination_retained"]]
    result = {
        "complete": True,
        "plan_sha256": audit.digest(directory / "plan.json"),
        "issuance_sha256": audit.digest(directory / "issuance.json"),
        "summary": summaries,
        "draws": evaluated,
        "adaptive_failures": failures,
        "adaptive_budget_constrained_rounds": [row["round"] for row in issuance if row["budget_constraint_active"]],
        "elapsed_seconds": time.perf_counter() - started,
    }
    audit.write(directory / "evaluation.json", result)
    LOGGER.info("최근 구간 재현 완료: 개별선택 %d/90회 보존, %.1f초", 90 - len(failures), result["elapsed_seconds"])
    return result


def exact(output=OUTPUT, chunk_size=50000):
    started = time.perf_counter()
    output = Path(output)
    current = read_gzip(output / "policies/1237.json.gz")
    if current["round"] != 1237 or current["train_until"] != 1236:
        raise ValueError("Wrong next-round policy")
    plan = audit.read(output / "plan.json")
    watched = {
        **plan["watched_sha256"],
        str(output / "policies/1237.json.gz"): audit.digest(output / "policies/1237.json.gz"),
    }
    audit.check_frozen(watched)
    records = [row for row in audit.read(audit.SNAPSHOT) if row["round"] <= 1236]
    history = [(row["round"], row["numbers"]) for row in records]
    all_clauses = {}
    policies = {}
    original_conditions = {}
    for window, policy in current["window_policies"].items():
        all_clauses.update({row["id"]: row for row in policy["clauses"]})
        original_conditions[f"window_{window}"] = {row["id"]: row for row in policy["clauses"]}
        policies[f"window_{window}"] = {
            "condition_ids": policy["condition_ids"],
            "calibration_window": policy["calibration_window"],
        }
    policies["adaptive"] = {
        "condition_ids": current["adaptive"]["condition_ids"],
        "validation_rounds": current["adaptive"]["validation_rounds"],
    }
    original_conditions["adaptive"] = all_clauses
    clauses = [all_clauses[key] for key in sorted(all_clauses)]
    lookup = {row["id"]: index for index, row in enumerate(clauses)}
    positions = {
        key: [lookup[identifier] for identifier in policy["condition_ids"]] for key, policy in policies.items()
    }
    for key, policy in policies.items():
        policy.update(
            {
                "removed": 0,
                "remaining": 0,
                "conditions": [
                    {
                        **original_conditions[key][clauses[index]["id"]],
                        "standalone_removed": 0,
                        "sequential_added_removed": 0,
                        "exclusive_removed": 0,
                    }
                    for index in positions[key]
                ],
                "families": [
                    {
                        "source_family": family,
                        "standalone_removed": 0,
                        "sequential_added_removed": 0,
                        "exclusive_removed": 0,
                    }
                    for family in current["all_family_names"]
                ],
            }
        )
    for clause in policies["adaptive"]["conditions"]:
        clause["selected_window_evidence"] = [
            {
                "window": decision["window"],
                "family": decision["family"],
                "calibration": next(
                    row
                    for row in current["window_policies"][str(decision["window"])]["clauses"]
                    if row["id"] == clause["id"]
                ),
            }
            for decision in current["adaptive"]["decisions"]
            if decision["chosen"]
            and decision["family"] in clause["source_families"]
            and clause["id"] in current["window_policies"][str(decision["window"])]["condition_ids"]
        ]
    family_positions = {
        key: [
            [index for index in positions[key] if family in clauses[index]["source_families"]]
            for family in current["all_family_names"]
        ]
        for key in policies
    }
    audit.write(
        output / "exact_plan.json",
        {"target_round": 1237, "watched_sha256": watched, "total_combinations": audit.TOTAL, "chunk_size": chunk_size},
    )
    candidates = audit.ExtremenessScorer.all_combinations()
    if candidates.shape != (audit.TOTAL, 6):
        raise RuntimeError("Wrong combination universe")
    weights, previous_key = 46 ** np.arange(5, -1, -1, dtype=np.int64), -1
    for offset in range(0, audit.TOTAL, chunk_size):
        end = offset + chunk_size
        chunk = candidates[offset:end]
        keys = chunk.astype(np.int64) @ weights
        if (
            np.any(chunk < 1)
            or np.any(chunk > 45)
            or np.any(np.diff(chunk.astype(np.int16), axis=1) <= 0)
            or keys[0] <= previous_key
            or np.any(np.diff(keys) <= 0)
        ):
            raise RuntimeError("Combination universe is invalid or has duplicate entries")
        previous_key = int(keys[-1])
        frame = audit.prepare(chunk, history)
        packed = catalog_api.masks(frame, clauses)
        width = (len(chunk) + 7) // 8
        for key, policy in policies.items():
            selected = packed[positions[key]]
            removed = audit.count(audit.union(selected, width))
            policy["removed"] += removed
            policy["remaining"] += len(chunk) - removed
            for condition, counts in zip(policy["conditions"], contributions(selected)):
                for field, value in counts.items():
                    condition[field] += value
                condition["current_active"] = bool(audit.active(condition, frame))
            masks = np.asarray([audit.union(packed[indices], width) for indices in family_positions[key]])
            for family, counts in zip(policy["families"], contributions(masks)):
                for field, value in counts.items():
                    family[field] += value
        if offset // chunk_size % 30 == 0:
            LOGGER.info(
                "최근구간 정책 전수 %s/%s (%.1f초)",
                f"{offset + len(chunk):,}",
                f"{audit.TOTAL:,}",
                time.perf_counter() - started,
            )
    for policy in policies.values():
        policy["removed_percent"] = 100 * policy["removed"] / audit.TOTAL
        for section in ("conditions", "families"):
            if sum(row["sequential_added_removed"] for row in policy[section]) != policy["removed"]:
                raise RuntimeError("Marginal contributions differ from exact union")
    audit.check_frozen(watched)
    result = {
        "complete": True,
        "target_round": 1237,
        "total_combinations": audit.TOTAL,
        "policies": policies,
        "elapsed_seconds": time.perf_counter() - started,
        "policy_sha256": audit.digest(output / "policies/1237.json.gz"),
    }
    audit.write(output / "exact_counts.json", result)
    for key, policy in policies.items():
        LOGGER.info("%s: %s 제외, %s 남음", key, f"{policy['removed']:,}", f"{policy['remaining']:,}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("replay", "exact"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.stage == "replay":
        run(args.output)
    else:
        exact(args.output)


if __name__ == "__main__":
    main()
