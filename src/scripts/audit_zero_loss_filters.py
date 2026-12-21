"""Maximal observed-zero-loss unions and a strictly chronological replay.

Run with ``python -m src.scripts.audit_zero_loss_filters --stage causal|exact``.
Outputs are isolated from the frozen experiments. No production settings change.
"""

import argparse
import csv
import hashlib
import json
import logging
import math
from pathlib import Path
import time

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api
from src.core import discrete_filter_conditions as legacy
from src.core.extremeness_scorer import ExtremenessScorer
from src.core.zero_loss_filter_policy import contributions, policy_masks, select_zero_loss
from src.scripts import compare_all_filters as source


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports/zero_loss_filters_20260906"
SNAPSHOT = ROOT / "reports/balanced_methods_20260906/run/draws.snapshot.json"
SOURCE_RUN = ROOT / "reports/discrete_conditions_20260906/run"
CURRENT_COUNTS = ROOT / "reports/all_filter_joint_20260906/current_condition_counts.json"
TOTAL = math.comb(45, 6)
BITCOUNTS = np.asarray([value.bit_count() for value in range(256)], dtype=np.uint8)
LOGGER = logging.getLogger(__name__)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    """Never replace a completed audit artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows):
    if not rows:
        raise ValueError("CSV rows must be explicit")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                    for key, value in row.items()
                }
            )


def inputs(stage, output):
    output = Path(output).resolve() / stage
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new output: completed and partial studies are preserved")
    manifest = read(ROOT / "reports/all_filter_joint_20260906/run/manifest.json")
    source.verify_inputs(manifest)
    watched = {str(ROOT / name): expected for name, expected in manifest["source_sha256"].items()}
    watched.update(manifest["input_sha256"])
    for path in (
        SNAPSHOT,
        SOURCE_RUN / "generation.json",
        ROOT / "data/lotto_numbers.db",
        Path(__file__),
        ROOT / "src/core/zero_loss_filter_policy.py",
    ):
        watched[str(path.resolve())] = digest(path)
    records = [row for row in read(SNAPSHOT) if row["round"] <= 1236]
    if [row["round"] for row in records] != list(range(1, 1237)):
        raise ValueError("The declared historical scope is exactly rounds 1..1236")
    return output, records, watched


def check_frozen(watched):
    for filename, expected in watched.items():
        if digest(filename) != expected:
            raise RuntimeError(f"Input or source changed during audit: {filename}")


def count(packed):
    return int(BITCOUNTS[packed].sum(dtype=np.int64))


def union(packed, width):
    return np.bitwise_or.reduce(packed, axis=0) if len(packed) else np.zeros(width, dtype=np.uint8)


def active(clause, frame):
    if not frame["availability"][clause["feature"]]:
        return False
    context = clause.get("context")
    return not context or tuple(frame["current_runs"][clause["feature"]]) == (context["value"], context["length"])


def families_for(clauses, ledger):
    return [
        {
            **family,
            "selected_condition_ids": [
                row["id"] for row in clauses if family["source_family"] in row["source_families"]
            ],
        }
        for family in ledger
    ]


def causal(output=OUTPUT):
    started = time.perf_counter()
    directory, records, watched = inputs("causal", output)
    frames = source.Frames(SOURCE_RUN, records)
    plan = {
        "interpretation": "Chronological retrospective replay; these historical outcomes were inspected previously",
        "rounds": [1147, 1236],
        "draws": 90,
        "tickets_per_arm_per_draw": 1000,
        "sample_candidates_per_draw": 30000,
        "threshold_grid": None,
        "selection": "Each draw: ALL conditions with historical_count=0, opportunities>0 in strict prior history",
        "minimum_opportunities": 1,
        "implicit_baseline": False,
        "catalog_refresh": "Every draw, using rounds 1 through target-1",
        "phase_order": "Freeze all 90 selected policies and issued tickets before grading any target",
        "models": list(source.MODES),
        "ranking": "Reuse eight frozen causal ranks, no outcome-based model choice",
        "production_changes": False,
        "watched_sha256": watched,
    }
    write(directory / "plan.json", plan)
    issued, issuance = {}, []
    for number in range(1147, 1237):
        catalog = catalog_api.build_catalog(frames.prior(number), round_num=number)
        policy = select_zero_loss(catalog)
        frame = frames.frame(number)
        packed, rejected = policy_masks(frame, policy)
        allowed = ~np.unpackbits(rejected, bitorder="little", count=len(frame["candidates"])).astype(bool)
        per_condition = BITCOUNTS[packed].sum(axis=1, dtype=np.int64)
        policy["sample_raw_removed"] = [int(value) for value in per_condition]
        policy["sample_size"] = len(allowed)
        policy["sample_removed"] = int((~allowed).sum())
        policy["active_condition_ids"] = [row["id"] for row in policy["clauses"] if active(row, frame)]
        for family in policy["families"]:
            indices = [
                index
                for index, row in enumerate(policy["clauses"])
                if family["source_family"] in row["source_families"]
            ]
            family["sample_standalone_removed"] = count(union(packed[indices], len(rejected)))
        path = directory / "policies" / f"{number}.json"
        write(path, policy)
        issued[f"{number}_rejected"] = rejected
        for mode in source.MODES:
            order = frame["orders"][mode]
            issued[f"{number}_{mode}"] = order[allowed[order]][:1000].astype(np.int32)
        issued[f"{number}_uniform_full"] = frame["orders"]["uniform"][:1000].astype(np.int32)
        issuance.append(
            {
                "round": number,
                "train_until": number - 1,
                "policy_sha256": digest(path),
                "sample_removed": policy["sample_removed"],
                "sample_size": len(allowed),
                "selected_conditions": len(policy["clauses"]),
                "active_conditions": len(policy["active_condition_ids"]),
            }
        )
        if (number - 1146) % 10 == 0:
            LOGGER.info("사전정보 재산정·발행 %d/90 (%.1f초)", number - 1146, time.perf_counter() - started)
    np.savez_compressed(directory / "issued.npz", **issued)
    check_frozen(watched)
    frozen = {
        "complete": True,
        "plan_sha256": digest(directory / "plan.json"),
        "issued_sha256": digest(directory / "issued.npz"),
        "draws": issuance,
        "elapsed_seconds": time.perf_counter() - started,
        "grading_started": False,
    }
    write(directory / "issuance.json", frozen)
    LOGGER.info("90회 전체 발행 동결 완료. 이제 실제 당첨번호 평가 시작")
    evaluated, failures = [], []
    for item in issuance:
        number = item["round"]
        path = directory / "policies" / f"{number}.json"
        if digest(path) != item["policy_sha256"]:
            raise RuntimeError("Policy changed after issuance")
        policy = read(path)
        winner = frames.winner(number)
        lost_masks = catalog_api.masks(winner, policy["clauses"], packed=False)[:, 0]
        retained = not bool(lost_masks.any())
        if not retained:
            failures.append(
                {
                    "round": number,
                    "numbers": winner["candidates"][0].tolist(),
                    "causes": [row for row, lost in zip(policy["clauses"], lost_masks) if lost],
                }
            )
        frame = frames.frame(number)
        source_target = frames.label(frame)
        for mode in (*source.MODES, "uniform_full"):
            indices = issued[f"{number}_{mode}"]
            result = source.grade_indices(frame, indices, True if mode == "uniform_full" else retained)
            result.update(
                {
                    "arm": mode,
                    "sample_removed": 0 if mode == "uniform_full" else item["sample_removed"],
                    "sample_size": len(frame["candidates"]),
                    "target_numbers": source_target["numbers"],
                }
            )
            evaluated.append(result)
    summaries = {
        mode: source.summarize([row for row in evaluated if row["arm"] == mode])
        for mode in (*source.MODES, "uniform_full")
    }
    family_failures = {}
    for failure in failures:
        for family in {family for clause in failure["causes"] for family in clause["source_families"]}:
            family_failures.setdefault(family, []).append(failure["round"])
    result = {
        "complete": True,
        "interpretation": plan["interpretation"],
        "issuance_sha256": digest(directory / "issuance.json"),
        "summary": summaries,
        "draws": evaluated,
        "winning_combinations_retained": 90 - len(failures),
        "winning_combinations_excluded": len(failures),
        "retention_draws": 90,
        "loss_rounds": [row["round"] for row in failures],
        "failure_details": failures,
        "family_loss_rounds": family_failures,
        "mean_sample_removed_percent": 100 * sum(row["sample_removed"] for row in issuance) / (90 * 30000),
        "elapsed_seconds": time.perf_counter() - started,
    }
    check_frozen(watched)
    if digest(directory / "issued.npz") != frozen["issued_sha256"]:
        raise RuntimeError("Issued predictions changed during evaluation")
    write(directory / "evaluation.json", result)
    LOGGER.info(
        "인과 재현 완료: 당첨6개 %d/90 보존, 제거 평균 %.4f%%, %.1f초",
        90 - len(failures),
        result["mean_sample_removed_percent"],
        result["elapsed_seconds"],
    )
    return result


def prepare(candidates, history):
    measured = legacy.prepare_conditions(candidates, history, round_num=1237)
    return catalog_api.augment_frame(
        {
            "round": 1237,
            "train_until": 1236,
            "candidates": candidates,
            "values": measured["values"],
            "availability": measured["availability"],
            "current_runs": measured["current_runs"],
        },
        history,
    )


def exact(output=OUTPUT, chunk_size=50000):
    started = time.perf_counter()
    directory, records, watched = inputs("exact", output)
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or not 1 <= chunk_size <= 100000:
        raise ValueError("Chunk size must be an integer in 1..100000")
    history = [(row["round"], row["numbers"]) for row in records]
    catalog = catalog_api.build_catalog(history, round_num=1237)
    policies = {"all_history": select_zero_loss(catalog)}
    policies["all_history"].update(
        {"window": {"start": 1, "end": 1236, "draws": 1236}, "retrospective_selection": True}
    )
    for length in (30, 90, 200):
        path = Path(output) / "windows" / f"policy_last_{length}.json"
        policies[f"last_{length}"] = read(path)
        watched[str(path.resolve())] = digest(path)
    old_counts = read(CURRENT_COUNTS)
    watched[str(CURRENT_COUNTS)] = digest(CURRENT_COUNTS)
    labels = {row["id"]: row for row in old_counts["rows"]}
    if old_counts["train_until"] != 1236 or old_counts["total_combinations"] != TOTAL:
        raise ValueError("Wrong standalone-count reference")
    if set(labels) != {row["id"] for row in catalog["conditions"]}:
        raise ValueError("Standalone-count reference contains a different catalogue")
    for clause in catalog["conditions"]:
        for field in ("historical_count", "opportunities", "percent", "train_until", "history_sha256"):
            if clause[field] != labels[clause["id"]][field]:
                raise ValueError("Standalone-count evidence differs from the current catalogue")
    plan = {
        "target_round": 1237,
        "train_until": 1236,
        "history_rounds": [1, 1236],
        "total_combinations": TOTAL,
        "chunk_size": chunk_size,
        "watched_sha256": watched,
        "claim": "Exact maximum OR removal within each declared fixed catalogue and observed window",
        "interpretation": "Retrospective selection; observed 100% retention is not a future guarantee",
        "family_marginal_order": "Sorted source family names; aliases overlap and are counted by union",
        "production_changes": False,
    }
    write(directory / "plan.json", plan)
    for key, policy in policies.items():
        write(directory / f"{key}_policy.json", policy)
    # IDs describe predicate semantics, not training evidence. Prefer latest evidence
    # only for the common evaluator; original evidence remains attached to each policy.
    common = {}
    for policy in policies.values():
        for clause in policy["clauses"]:
            common[clause["id"]] = clause
    clauses = [common[key] for key in sorted(common)]
    positions = {row["id"]: index for index, row in enumerate(clauses)}
    lookup = {key: [positions[row["id"]] for row in policy["clauses"]] for key, policy in policies.items()}
    results = {}
    for key, policy in policies.items():
        results[key] = {
            "window": policy["window"],
            "retrospective_selection": True,
            "catalog_train_until": policy["train_until"],
            "selected_conditions": len(policy["clauses"]),
            "removed": 0,
            "remaining": 0,
            "conditions": [
                {
                    **row,
                    "condition_name_ko": labels.get(row["id"], {}).get("condition_name_ko", row["name"]),
                    "standalone_removed": 0,
                    "sequential_added_removed": 0,
                    "exclusive_removed": 0,
                    "current_active": None,
                }
                for row in policy["clauses"]
            ],
            "families": [
                {**row, "standalone_removed": 0, "sequential_added_removed": 0, "exclusive_removed": 0}
                for row in families_for(policy["clauses"], catalog["family_ledger"])
            ],
        }
    family_positions = {
        key: [[positions[identifier] for identifier in row["selected_condition_ids"]] for row in result["families"]]
        for key, result in results.items()
    }
    candidates = ExtremenessScorer.all_combinations()
    if candidates.shape != (TOTAL, 6):
        raise RuntimeError("Universe has wrong dimensions")
    previous_key = -1
    weights = 46 ** np.arange(5, -1, -1, dtype=np.int64)
    universe_hash = hashlib.sha256()
    for offset in range(0, TOTAL, chunk_size):
        end = offset + chunk_size
        chunk = candidates[offset:end]
        keys = chunk.astype(np.int64) @ weights
        if (
            np.any(chunk < 1)
            or np.any(chunk > 45)
            or np.any(np.diff(chunk, axis=1) <= 0)
            or keys[0] <= previous_key
            or np.any(np.diff(keys) <= 0)
        ):
            raise RuntimeError("Universe is not all distinct sorted valid tickets")
        previous_key = int(keys[-1])
        universe_hash.update(chunk.astype(np.uint8).tobytes())
        frame = prepare(chunk, history)
        packed = catalog_api.masks(frame, clauses)
        width = (len(chunk) + 7) // 8
        for key, result in results.items():
            selected = packed[lookup[key]]
            joint = union(selected, width)
            removed = count(joint)
            result["removed"] += removed
            result["remaining"] += len(chunk) - removed
            metrics = contributions(selected)
            if sum(row["sequential_added_removed"] for row in metrics) != removed:
                raise RuntimeError("Condition marginal removals do not equal union")
            for clause, delta in zip(result["conditions"], metrics):
                for field, value in delta.items():
                    clause[field] += value
                clause["current_active"] = bool(active(clause, frame))
            family_masks = np.asarray([union(packed[indices], width) for indices in family_positions[key]])
            family_metrics = contributions(family_masks)
            if sum(row["sequential_added_removed"] for row in family_metrics) != removed:
                raise RuntimeError("Family marginal removals do not equal union")
            for family, delta in zip(result["families"], family_metrics):
                for field, value in delta.items():
                    family[field] += value
        if offset // chunk_size % 20 == 0:
            LOGGER.info(
                "전체 조합 %s/%s 검사 (%.1f초)", f"{offset + len(chunk):,}", f"{TOTAL:,}", time.perf_counter() - started
            )
    checked = 0
    for result in results.values():
        result["removed_percent"] = 100 * result["removed"] / TOTAL
        result["active_conditions"] = sum(row["current_active"] for row in result["conditions"])
        for clause in result["conditions"]:
            if clause["id"] in labels:
                checked += 1
                if clause["standalone_removed"] != labels[clause["id"]]["whole_universe_raw_excluded"]:
                    raise RuntimeError("Standalone count differs from frozen full-universe audit")
        for family in result["families"]:
            family["selected_condition_count"] = len(family["selected_condition_ids"])
    all_selected = {row["id"] for row in policies["all_history"]["clauses"]}
    decisions = [
        {
            **row,
            "selected": row["id"] in all_selected,
            "selection_reason": "observed_zero"
            if row["id"] in all_selected
            else "unknown_opportunity"
            if row["opportunities"] == 0
            else "historical_winner_loss",
        }
        for row in old_counts["rows"]
    ]
    result = {
        "complete": True,
        **plan,
        "policies": results,
        "catalog_counts": catalog["counts"],
        "universe_sha256": universe_hash.hexdigest(),
        "standalone_reference_checks": checked,
        "elapsed_seconds": time.perf_counter() - started,
    }
    check_frozen(watched)
    write(directory / "counts.json", result)
    write(directory / "all_condition_decisions.json", decisions)
    write_csv(directory / "all_condition_decisions.csv", decisions)
    for key, measured in results.items():
        write_csv(directory / f"{key}_conditions.csv", measured["conditions"])
        write_csv(directory / f"{key}_families.csv", measured["families"])
        LOGGER.info(
            "%s: %s 제외 → %s 남음 (%.4f%% 제거)",
            key,
            f"{measured['removed']:,}",
            f"{measured['remaining']:,}",
            measured["removed_percent"],
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("causal", "exact"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--chunk-size", type=int, default=50000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.stage == "causal":
        causal(args.output)
    else:
        exact(args.output, args.chunk_size)


if __name__ == "__main__":
    main()
