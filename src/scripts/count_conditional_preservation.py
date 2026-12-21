"""Count the six frozen conditional policies over the complete combination universe."""

import argparse
import json
import logging
from pathlib import Path
import time

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.zero_loss_filter_policy import contributions
from src.scripts import audit_rolling_filters as rolling
from src.scripts import audit_zero_loss_filters as audit


OUTPUT = audit.ROOT / "reports/conditional_preservation_20260906/run"
LOGGER = logging.getLogger(__name__)


def signature(clause):
    return json.dumps(
        {key: clause.get(key) for key in ("feature", "op", "value", "context")}, sort_keys=True, ensure_ascii=False
    )


def exact(output=OUTPUT):
    started = time.perf_counter()
    output = Path(output)
    path = output / "policies/1237.json.gz"
    current_path = output / "current_selection.json"
    frozen_current = audit.read(current_path)
    if (
        frozen_current.get("round") != 1237
        or frozen_current.get("target_outcome_used") is not False
        or frozen_current.get("policy_sha256") != audit.digest(path)
    ):
        raise RuntimeError("Current policy differs from its outcome-free issuance freeze")
    current = rolling.read_gzip(path)
    if current["round"] != 1237 or current["train_until"] != 1236:
        raise ValueError("Expected the frozen current 1237 policy")
    watched = dict(audit.read(output / "plan.json")["watched_sha256"])
    audit.check_frozen(watched)
    for item in (path, current_path, Path(__file__), audit.CURRENT_COUNTS):
        watched[str(item.resolve())] = audit.digest(item)
    audit.check_frozen(watched)
    audit.write(
        output / "exact_plan.json",
        {"target_round": 1237, "total_combinations": audit.TOTAL, "watched_sha256": watched},
    )
    records = [row for row in audit.read(audit.SNAPSHOT) if row["round"] <= 1236]
    history = [(row["round"], row["numbers"]) for row in records]
    unique, policies = {}, {}
    for key, profile in current["profiles"].items():
        clauses = profile["clauses"]
        for clause in clauses:
            identifier = clause["id"]
            if identifier in unique and signature(unique[identifier]) != signature(clause):
                raise ValueError("One condition identifier has different predicates")
            unique[identifier] = clause
        policies[key] = {
            "target_percent": profile["target_percent"],
            "source_round": profile["source_round"],
            "fallback_reason": profile.get("fallback_reason"),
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
    indices = {key: [lookup[row["id"]] for row in policy["conditions"]] for key, policy in policies.items()}
    family_indices = {
        key: [[lookup[identifier] for identifier in row["selected_condition_ids"]] for row in policy["families"]]
        for key, policy in policies.items()
    }
    candidates = np.asarray(audit.ExtremenessScorer.all_combinations())
    if candidates.shape != (audit.TOTAL, 6) or candidates.dtype.kind not in "iu":
        raise ValueError("Wrong universe dimensions or noninteger numbers")
    weights = 46 ** np.arange(5, -1, -1, dtype=np.int64)
    previous_key = -1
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
            raise ValueError("Invalid or duplicate combination universe")
        previous_key = int(keys[-1])
        frame = audit.prepare(chunk, history)
        packed = catalog_api.masks(frame, clauses)
        width = (len(chunk) + 7) // 8
        for key, policy in policies.items():
            chosen = packed[indices[key]]
            removed = audit.count(audit.union(chosen, width))
            policy["removed"] += removed
            policy["remaining"] += len(chunk) - removed
            for row, contribution in zip(policy["conditions"], contributions(chosen)):
                for field, amount in contribution.items():
                    row[field] += amount
                row["current_active"] = bool(audit.active(row, frame))
            family_masks = np.asarray([audit.union(packed[item], width) for item in family_indices[key]])
            for row, contribution in zip(policy["families"], contributions(family_masks)):
                for field, amount in contribution.items():
                    row[field] += amount
        if offset // 50000 % 30 == 0:
            LOGGER.info(
                "조건부 전수 %s/%s (%.1f초)", f"{offset + len(chunk):,}", f"{audit.TOTAL:,}", time.perf_counter() - started
            )
    references = {row["id"]: row for row in audit.read(audit.CURRENT_COUNTS)["rows"]}
    reference_checks, unreferenced = 0, set()
    for policy in policies.values():
        if policy["removed"] + policy["remaining"] != audit.TOTAL or policy["remaining"] < 1000:
            raise RuntimeError("Universe counts or actual ticket budget do not match")
        policy["removed_percent"] = 100 * policy["removed"] / audit.TOTAL
        for rows in (policy["conditions"], policy["families"]):
            if sum(row["sequential_added_removed"] for row in rows) != policy["removed"]:
                raise RuntimeError("Marginal contributions do not sum to the union")
        for row in policy["conditions"]:
            reference = references.get(row["id"])
            if reference is None:
                unreferenced.add(row["id"])
            elif signature(reference) != signature(row):
                raise RuntimeError("Condition identifier differs from the reference predicate")
            elif row["standalone_removed"] != reference["whole_universe_raw_excluded"]:
                raise RuntimeError("Condition count differs from the existing independent complete counter")
            else:
                reference_checks += 1
    audit.check_frozen(watched)
    result = {
        "complete": True,
        "target_round": 1237,
        "policy_sha256": audit.digest(path),
        "total_combinations": audit.TOTAL,
        "policies": policies,
        "standalone_reference_checks": reference_checks,
        "older_conditions_not_in_current_reference": sorted(unreferenced),
        "interpretation": "Exactly the replayed current policies, no candidate-percentage cap or replacement policy",
        "elapsed_seconds": time.perf_counter() - started,
    }
    audit.write(output / "exact_counts.json", result)
    for key, policy in policies.items():
        LOGGER.info("%s: %s 제외 / %s 남음", key, f"{policy['removed']:,}", f"{policy['remaining']:,}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    exact(args.output)


if __name__ == "__main__":
    main()
