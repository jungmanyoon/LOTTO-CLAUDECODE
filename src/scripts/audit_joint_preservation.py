"""Joint 95/90 percent preservation constraints, causal replay and exact gate.

The candidate-removal cap is an additional regularizer, separate from historical
winning-draw preservation. A sampled cap is verified on the full current universe.
"""

import argparse
import logging
from pathlib import Path
import time

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.joint_preservation_policy import historical_masks, select_policy
from src.core.zero_loss_filter_policy import contributions
from src.scripts import audit_rolling_filters as rolling
from src.scripts import audit_zero_loss_filters as audit
from src.scripts import compare_all_filters as source


OUTPUT = audit.ROOT / "reports/joint_preservation_20260906/run"
TARGETS = (95, 90)
PROFILES = {"95": (95, None), "90": (90, None), "joint_only_95": (95, 29000), "joint_only_90": (90, 29000)}
WINDOWS = (30, 60, 90, 120, 200)
LOGGER = logging.getLogger(__name__)


def serial_selection(selection, catalog, history, sample_counts):
    result = {key: value for key, value in selection.items() if key not in ("union_mask", "winner_union_mask")}
    result["clauses"] = []
    for index in selection["selected_indices"]:
        result["clauses"].append(
            {
                **catalog["conditions"][index],
                "sample_standalone_removed": int(sample_counts[index]),
                "recent_evidence": [
                    {
                        "window": window,
                        "lost": int(history["winner_masks"][index, -window:].sum()),
                        "opportunities": int(history["opportunities"][index, position]),
                    }
                    for position, window in enumerate(WINDOWS)
                ],
            }
        )
    result["window_loss_rounds"] = [
        [
            number
            for number, lost in zip(history["window_rounds"][-window:], selection["winner_union_mask"][-window:])
            if lost
        ]
        for window in WINDOWS
    ]
    return result


def exact_single_alternative(catalog, historical, target, references):
    """All individually feasible current exact masks compete as a safe backup.

    This is the best *single condition*, not a global joint optimum. It is only
    used after the full-universe gate if the sampled greedy union exceeds its cap.
    """
    cap = audit.TOTAL * (100 - target) // 100
    losses = np.asarray([historical["winner_masks"][:, -window:].sum(axis=1) for window in WINDOWS]).T
    caps = np.asarray([window * (100 - target) // 100 for window in WINDOWS])
    eligible = np.all(historical["opportunities"] > 0, axis=1) & np.all(losses <= caps, axis=1)
    choices = [
        index
        for index, row in enumerate(catalog["conditions"])
        if eligible[index] and 0 < references[row["id"]]["whole_universe_raw_excluded"] <= cap
    ]
    if not choices:
        return {"clauses": [], "exact_standalone_removed": 0, "candidate_scope": "Exact empty backup"}
    best = max(
        choices,
        key=lambda index: (references[catalog["conditions"][index]["id"]]["whole_universe_raw_excluded"], -index),
    )
    return {
        "clauses": [catalog["conditions"][best]],
        "condition_index": best,
        "exact_standalone_removed": references[catalog["conditions"][best]["id"]]["whole_universe_raw_excluded"],
        "window_losses": losses[best].astype(int).tolist(),
        "window_loss_caps": caps.astype(int).tolist(),
        "candidate_scope": "Best exact safe single condition; distinct from replayed sampled greedy policy",
    }


def run(output=OUTPUT):
    started = time.perf_counter()
    output = Path(output).resolve()
    directory, records, watched = audit.inputs(output.name, output.parent)
    for path in (
        Path(__file__),
        audit.ROOT / "src/core/joint_preservation_policy.py",
        audit.CURRENT_COUNTS,
        audit.ROOT / "src/core/rolling_zero_loss_policy.py",
    ):
        watched[str(path.resolve())] = audit.digest(path)
    frames = source.Frames(audit.SOURCE_RUN, records)
    plan = {
        "interpretation": "Retrospective chronological replay on previously inspected data",
        "targets_percent": list(TARGETS),
        "profiles": {
            key: {"target_percent": value[0], "explicit_sample_removal_cap": value[1]}
            for key, value in PROFILES.items()
        },
        "joint_historical_windows": list(WINDOWS),
        "historical_constraint": "OR winner losses in EACH prior window <= floor(window*(100-target)/100)",
        "candidate_constraint": "Compare historical-only (reserve1000) and added sample removal cap of5/10 percent",
        "candidate_cap_note": "Sample regularization, not an exact universe cap; current exact gate follows separately",
        "scope": "All catalogue families and every discrete condition; positive opportunities in all windows",
        "search": "Greedy maximal feasible additions, not globally optimal",
        "future_retention_guarantee": False,
        "common_condition_frequency_grid": None,
        "evaluation_rounds": [1207, 1236],
        "evaluation_draws": 30,
        "tickets_per_arm_per_draw": 1000,
        "ranks": list(source.MODES),
        "reference_features": "Entire strictly prior history",
        "phase_order": "Freeze each target's policy, tickets and hashes BEFORE reading that target's outcome",
        "current_exact_backup": "Predeclare best exact safe singleton; if sample union exceeds full cap use backup",
        "production_changes": False,
        "watched_sha256": watched,
    }
    audit.write(directory / "plan.json", plan)
    evaluated, issuance = [], []
    for number in range(1207, 1238):
        prior = frames.prior(number)
        catalog = catalog_api.build_catalog(prior, round_num=number)
        historical = historical_masks(catalog, prior, WINDOWS)
        frame = audit.prepare(frames.frame(1236)["candidates"], prior) if number == 1237 else frames.frame(number)
        packed = catalog_api.masks(frame, catalog)
        raw_counts = audit.BITCOUNTS[packed].sum(axis=1, dtype=np.int64)
        selections = {
            key: select_policy(
                packed, historical, target, n_candidates=len(frame["candidates"]), candidate_removal_cap=cap
            )
            for key, (target, cap) in PROFILES.items()
        }
        policy = {
            "round": number,
            "train_until": number - 1,
            "catalog_counts": catalog["counts"],
            "reference_history_sha256": catalog["history_sha256"],
            "family_ledger": catalog["family_ledger"],
            "profiles": {
                target: serial_selection(selection, catalog, historical, raw_counts)
                for target, selection in selections.items()
            },
        }
        if number == 1237:
            references = {row["id"]: row for row in audit.read(audit.CURRENT_COUNTS)["rows"]}
            if set(references) != set(historical["condition_ids"]):
                raise RuntimeError("Current exact reference catalogue differs")
            for target in TARGETS:
                policy["profiles"][str(target)]["exact_safe_single_alternative"] = exact_single_alternative(
                    catalog, historical, target, references
                )
            all_rows = []
            for index, condition in enumerate(catalog["conditions"]):
                row = {
                    **condition,
                    "sample_standalone_removed": int(raw_counts[index]),
                    "exact_standalone_removed": references[condition["id"]]["whole_universe_raw_excluded"],
                    "condition_name_ko": references[condition["id"]]["condition_name_ko"],
                    "recent_evidence": [
                        {
                            "window": window,
                            "lost": int(historical["winner_masks"][index, -window:].sum()),
                            "opportunities": int(historical["opportunities"][index, column]),
                        }
                        for column, window in enumerate(WINDOWS)
                    ],
                }
                for target, selection in selections.items():
                    row[f"eligible_{target}"] = index in selection["eligible_indices"]
                    row[f"selected_{target}"] = index in selection["selected_indices"]
                all_rows.append(row)
            rolling.write_gzip(directory / "all_conditions_1237.json.gz", all_rows)
        path = directory / "policies" / f"{number}.json.gz"
        rolling.write_gzip(path, policy)
        if number == 1237:
            audit.write(
                directory / "current_selection.json",
                {"round": number, "policy_sha256": audit.digest(path), "target_outcome_used": False},
            )
            break
        arrays = {}
        for target, selection in selections.items():
            allowed = ~np.unpackbits(selection["union_mask"], bitorder="little", count=30000).astype(bool)
            for mode in source.MODES:
                order = frame["orders"][mode]
                arrays[f"target_{target}_{mode}"] = order[allowed[order]][:1000].astype(np.int32)
        arrays["uniform_full"] = frame["orders"]["uniform"][:1000].astype(np.int32)
        arm_profiles = {f"target_{key}_{mode}": key for key in PROFILES for mode in source.MODES}
        issued_path = directory / "issued" / f"{number}.npz"
        issued_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(issued_path, **arrays)
        frozen = {
            "round": number,
            "train_until": number - 1,
            "target_graded": False,
            "policy_sha256": audit.digest(path),
            "issued_sha256": audit.digest(issued_path),
        }
        audit.write(issued_path.with_suffix(".json"), frozen)
        issuance.append(frozen)
        winner = frames.winner(number)
        retained, failures = {}, {}
        for target in PROFILES:
            selected = policy["profiles"][target]["clauses"]
            lost = catalog_api.masks(winner, selected, packed=False)[:, 0]
            retained[target] = not bool(lost.any())
            failures[target] = [row for row, excluded in zip(selected, lost) if excluded]
        frames.label(frame)
        for arm, indices in arrays.items():
            target = arm_profiles.get(arm)
            result = source.grade_indices(frame, indices, True if target is None else retained[target])
            result.update(
                {
                    "arm": arm,
                    "target_percent": PROFILES[target][0] if target is not None else None,
                    "profile": target,
                    "candidate_regularizer": target in ("95", "90"),
                    "sample_removed": 0 if target is None else selections[target]["removed"],
                    "sample_size": 30000,
                    "failure_conditions": [] if target is None else failures[target],
                }
            )
            evaluated.append(result)
        if audit.digest(path) != frozen["policy_sha256"] or audit.digest(issued_path) != frozen["issued_sha256"]:
            raise RuntimeError("Frozen prediction changed during scoring")
        LOGGER.info("공동95/90 목표 %d/30 평가 완료 (%.1f초)", number - 1206, time.perf_counter() - started)
    audit.check_frozen(watched)
    audit.write(directory / "issuance.json", {"complete": True, "draws": issuance})
    summary = {}
    for arm in sorted({row["arm"] for row in evaluated}):
        rows = [row for row in evaluated if row["arm"] == arm]
        measured = source.summarize(rows)
        measured["fair_equal_budget_comparison"] = len(rows) == 30 and measured["full_budget"]
        measured["loss_rounds"] = [row["round"] for row in rows if not row["winning_combination_retained"]]
        measured["mean_sample_removed_percent"] = 100 * sum(row["sample_removed"] for row in rows) / (30 * 30000)
        target = rows[0]["target_percent"]
        measured["target_percent"] = target
        measured["observed_retention_target_met"] = (
            target is None or 100 * measured["winning_combinations_retained"] >= 30 * target
        )
        summary[arm] = measured
    result = {
        "complete": True,
        "plan_sha256": audit.digest(directory / "plan.json"),
        "issuance_sha256": audit.digest(directory / "issuance.json"),
        "summary": summary,
        "draws": evaluated,
        "elapsed_seconds": time.perf_counter() - started,
    }
    audit.write(directory / "evaluation.json", result)
    LOGGER.info(
        "공동목표 재현 완료:95%% %d/30,90%% %d/30 (%.1f초)",
        summary["target_95_uniform"]["winning_combinations_retained"],
        summary["target_90_uniform"]["winning_combinations_retained"],
        result["elapsed_seconds"],
    )
    return result


def exact(output=OUTPUT):
    started = time.perf_counter()
    output = Path(output)
    policy_path = output / "policies/1237.json.gz"
    current = rolling.read_gzip(policy_path)
    watched = {**audit.read(output / "plan.json")["watched_sha256"], str(policy_path): audit.digest(policy_path)}
    audit.check_frozen(watched)
    records = [row for row in audit.read(audit.SNAPSHOT) if row["round"] <= 1236]
    history = [(row["round"], row["numbers"]) for row in records]
    unique, policies = {}, {}
    for target, profile in current["profiles"].items():
        alternatives = [("greedy", profile["clauses"])]
        if "exact_safe_single_alternative" in profile:
            alternatives.append(("exact_single", profile["exact_safe_single_alternative"]["clauses"]))
        for kind, clauses in alternatives:
            unique.update({row["id"]: row for row in clauses})
            policies[f"target_{target}_{kind}"] = {
                "target_percent": profile["target_percent"],
                "profile": target,
                "candidate_regularizer": target in ("95", "90"),
                "kind": kind,
                "clauses": clauses,
                "removed": 0,
                "remaining": 0,
                "conditions": [
                    {**row, "standalone_removed": 0, "sequential_added_removed": 0, "exclusive_removed": 0}
                    for row in clauses
                ],
                "families": [
                    {**row, "standalone_removed": 0, "sequential_added_removed": 0, "exclusive_removed": 0}
                    for row in audit.families_for(clauses, current["family_ledger"])
                ],
            }
    clauses = [unique[key] for key in sorted(unique)]
    lookup = {row["id"]: index for index, row in enumerate(clauses)}
    indices = {key: [lookup[row["id"]] for row in policy["clauses"]] for key, policy in policies.items()}
    families = {
        key: [[lookup[identifier] for identifier in row["selected_condition_ids"]] for row in policy["families"]]
        for key, policy in policies.items()
    }
    audit.write(
        output / "exact_plan.json", {"target_round": 1237, "total_combinations": audit.TOTAL, "watched_sha256": watched}
    )
    candidates = audit.ExtremenessScorer.all_combinations()
    if candidates.shape != (audit.TOTAL, 6):
        raise RuntimeError("Wrong universe dimensions")
    weights, previous_key = 46 ** np.arange(5, -1, -1, dtype=np.int64), -1
    for offset in range(0, audit.TOTAL, 50000):
        end = offset + 50000
        chunk = candidates[offset:end]
        keys = chunk.astype(np.int64) @ weights
        if (
            np.any(chunk < 1)
            or np.any(chunk > 45)
            or np.any(np.diff(chunk.astype(np.int16), axis=1) <= 0)
            or keys[0] <= previous_key
            or np.any(np.diff(keys) <= 0)
        ):
            raise RuntimeError("Invalid or duplicate universe combinations")
        previous_key = int(keys[-1])
        frame = audit.prepare(chunk, history)
        packed = catalog_api.masks(frame, clauses)
        width = (len(chunk) + 7) // 8
        for key, policy in policies.items():
            chosen = packed[indices[key]]
            removed = audit.count(audit.union(chosen, width))
            policy["removed"] += removed
            policy["remaining"] += len(chunk) - removed
            for row, measured in zip(policy["conditions"], contributions(chosen)):
                for field, amount in measured.items():
                    row[field] += amount
                row["current_active"] = bool(audit.active(row, frame))
            family_masks = np.asarray([audit.union(packed[item], width) for item in families[key]])
            for row, measured in zip(policy["families"], contributions(family_masks)):
                for field, amount in measured.items():
                    row[field] += amount
        if offset // 50000 % 30 == 0:
            LOGGER.info(
                "공동목표 전수 %s/%s (%.1f초)", f"{offset + len(chunk):,}", f"{audit.TOTAL:,}", time.perf_counter() - started
            )
    references = {row["id"]: row for row in audit.read(audit.CURRENT_COUNTS)["rows"]}
    for policy in policies.values():
        policy["removed_percent"] = 100 * policy["removed"] / audit.TOTAL
        policy["removal_cap"] = (
            audit.TOTAL * (100 - policy["target_percent"]) // 100
            if policy["candidate_regularizer"]
            else audit.TOTAL - 1000
        )
        policy["exact_candidate_cap_passed"] = policy["removed"] <= policy["removal_cap"]
        for rows in (policy["conditions"], policy["families"]):
            if sum(row["sequential_added_removed"] for row in rows) != policy["removed"]:
                raise RuntimeError("Exact marginal contributions do not sum to union")
        for row in policy["conditions"]:
            if row["standalone_removed"] != references[row["id"]]["whole_universe_raw_excluded"]:
                raise RuntimeError("Standalone counts differ from full-universe reference")
    chosen = {}
    for target in PROFILES:
        greedy, backup = f"target_{target}_greedy", f"target_{target}_exact_single"
        if target.startswith("joint_only"):
            if not policies[greedy]["exact_candidate_cap_passed"]:
                raise RuntimeError("Historical-only full universe cannot supply the1000 verified sample survivors")
            chosen[target] = greedy
            continue
        if not policies[backup]["exact_candidate_cap_passed"]:
            raise RuntimeError("Predeclared exact-safe backup violates its cap")
        chosen[str(target)] = greedy if policies[greedy]["exact_candidate_cap_passed"] else backup
    audit.check_frozen(watched)
    result = {
        "complete": True,
        "target_round": 1237,
        "policy_sha256": audit.digest(policy_path),
        "total_combinations": audit.TOTAL,
        "policies": policies,
        "current_gate_selected": chosen,
        "interpretation": "If exact gate selects backup, it is a current adjustment not the replayed greedy policy",
        "elapsed_seconds": time.perf_counter() - started,
    }
    audit.write(output / "exact_counts.json", result)
    for target, key in chosen.items():
        LOGGER.info(
            "%s 정책 전수 통과: %s, %s 제외, %s 남음",
            target,
            policies[key]["kind"],
            f"{policies[key]['removed']:,}",
            f"{policies[key]['remaining']:,}",
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("replay", "exact"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.stage == "replay":
        run(args.output)
    else:
        exact(args.output)


if __name__ == "__main__":
    main()
