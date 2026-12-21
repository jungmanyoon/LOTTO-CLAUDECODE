"""Maximum OR exclusion among all historically observed, zero-loss clauses.

This is an exact statement about a fixed catalogue and its calibration history,
not a guarantee for future winning draws. Unknown opportunities are ineligible.
"""

import copy
import json
import math
from numbers import Integral, Real

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api


POPCOUNT = np.asarray([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _strings(value, name, *, nonempty=True):
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{name} must be a list of unique nonempty strings")
    if any(not isinstance(item, str) or not item for item in value) or len(set(value)) != len(value):
        raise ValueError(f"{name} must be a list of unique nonempty strings")
    return value


def _identity(source):
    if not isinstance(source, dict):
        raise ValueError("Catalogue or policy must be a dictionary")
    cutoff = _integer(source.get("train_until"), "train_until", 1)
    if _integer(source.get("round_num"), "round_num", 2) != cutoff + 1:
        raise ValueError("Prediction round must immediately follow the evidence cutoff")
    history_count = _integer(source.get("history_count"), "history_count", 1)
    if history_count > cutoff:
        raise ValueError("History count exceeds the evidence cutoff")
    digest = source.get("history_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError("History identity must be a lowercase SHA256 digest")
    return cutoff, history_count, digest


def _clauses(source, clauses):
    cutoff, history_count, digest = _identity(source)
    if not isinstance(clauses, list):
        raise ValueError("Conditions must be a list")
    identifiers, semantics = set(), set()
    for clause in clauses:
        if not isinstance(clause, dict):
            raise ValueError("Each condition must be a dictionary")
        identifier = clause.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Condition IDs must be unique nonempty strings")
        identifiers.add(identifier)
        if (
            _integer(clause.get("train_until"), "condition train_until", 1) != cutoff
            or _integer(clause.get("history_count"), "condition history_count", 1) != history_count
            or clause.get("history_sha256") != digest
        ):
            raise ValueError("Condition evidence differs from its catalogue or policy")
        numerator = _integer(clause.get("historical_count"), "historical_count")
        denominator = _integer(clause.get("opportunities"), "opportunities")
        if not numerator <= denominator <= history_count:
            raise ValueError("Require 0 <= historical_count <= opportunities <= history_count")
        percent, evidence = clause.get("percent"), clause.get("evidence")
        if denominator == 0:
            if percent is not None or evidence != "unknown_opportunity":
                raise ValueError("Zero opportunities require unknown evidence and a null percentage")
        elif (
            isinstance(percent, (bool, np.bool_))
            or not isinstance(percent, Real)
            or not math.isfinite(percent)
            or not math.isclose(percent, 100 * numerator / denominator, rel_tol=1e-12, abs_tol=1e-12)
            or evidence != "observed_history"
        ):
            raise ValueError("Percentage or evidence disagrees with the observed counts")
        feature = clause.get("feature")
        if not isinstance(feature, str) or not feature or clause.get("op") not in catalog_api.OPERATORS:
            raise ValueError("Conditions require a feature and a supported operator")
        boundary = clause.get("value")
        sequence = boundary if clause["op"] == "not_in" else [boundary]
        if not isinstance(sequence, (list, tuple)) or any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value)
            for value in sequence
        ):
            raise ValueError("Condition boundaries must be finite numbers")
        context = clause.get("context")
        if context is not None:
            if (
                not isinstance(context, dict)
                or context.get("kind") != "exact_run"
                or clause["op"] != "eq"
                or context.get("value") != boundary
            ):
                raise ValueError("Invalid exact-run condition")
            _integer(context.get("length"), "exact-run length", 1)
        semantic = json.dumps([feature, clause["op"], boundary, context], sort_keys=True, allow_nan=False)
        if semantic in semantics:
            raise ValueError("Duplicate semantic condition evidence")
        semantics.add(semantic)
        _strings(clause.get("source_families"), "source_families")
        _strings(clause.get("aliases"), "aliases")
    return clauses


def select_zero_loss(catalog):
    """Select every 0/n condition with n>0, preserving complete family provenance.

    For a fixed OR-exclusion catalogue, any feasible zero-loss subset contains
    only individually zero-loss clauses. Their full union therefore dominates
    every feasible subset, including subsets spanning different filter families.
    """
    _identity(catalog)
    clauses = _clauses(catalog, catalog.get("conditions"))
    counts = catalog.get("counts", {})
    if not isinstance(counts, dict) or _integer(counts.get("conditions"), "catalogue condition count") != len(clauses):
        raise ValueError("Catalogue condition count differs from its conditions")
    ledger = catalog.get("family_ledger")
    if not isinstance(ledger, list):
        raise ValueError("A complete family ledger is required")
    families = {}
    for row in ledger:
        if not isinstance(row, dict):
            raise ValueError("Family ledger entries must be dictionaries")
        family = row.get("source_family")
        if not isinstance(family, str) or not family or family in families:
            raise ValueError("Source family identities must be unique nonempty strings")
        _strings(row.get("raw_features"), "family raw_features")
        _strings(row.get("canonical_features"), "family canonical_features")
        families[family] = row
    if _integer(counts.get("source_families"), "catalogue family count") != len(families):
        raise ValueError("Catalogue family count differs from its ledger")
    aliases = catalog.get("aliases")
    if not isinstance(aliases, dict):
        raise ValueError("Explicit canonical-to-source aliases are required")
    for clause in clauses:
        feature = clause["feature"]
        expected_aliases = _strings(aliases.get(feature), "catalogue aliases")
        if set(clause["aliases"]) != set(expected_aliases):
            raise ValueError("Condition aliases differ from its catalogue")
        for family in clause["source_families"]:
            if family not in families or feature not in families[family]["canonical_features"]:
                raise ValueError("Condition source family is absent from the complete family ledger")
    selected = [clause for clause in clauses if clause["historical_count"] == 0 and clause["opportunities"] > 0]
    family_results = []
    for family, row in families.items():
        all_members = [clause for clause in clauses if family in clause["source_families"]]
        if _integer(row.get("condition_count"), "family condition count") != len(all_members):
            raise ValueError("Family condition count differs from its declared source memberships")
        selected_ids = [clause["id"] for clause in selected if family in clause["source_families"]]
        family_results.append(
            {
                **copy.deepcopy(row),
                "selected_condition_ids": selected_ids,
                "selected_condition_count": len(selected_ids),
            }
        )
    return {
        "train_until": catalog["train_until"],
        "round_num": catalog["round_num"],
        "history_count": catalog["history_count"],
        "history_sha256": catalog["history_sha256"],
        "clauses": copy.deepcopy(selected),
        "condition_ids": [clause["id"] for clause in selected],
        "counts": {
            "conditions_total": len(clauses),
            "selected": len(selected),
            "rejected_observed": sum(clause["historical_count"] > 0 for clause in clauses),
            "rejected_unknown": sum(clause["opportunities"] == 0 for clause in clauses),
            "source_families": len(families),
            "selected_source_families": sum(bool(row["selected_condition_ids"]) for row in family_results),
        },
        "families": family_results,
        "aliases": copy.deepcopy(aliases),
        "criterion": "historical_count == 0 and opportunities > 0; no support threshold or family limit",
        "proof_scope": "Maximum OR exclusion within this fixed catalogue and its observed calibration history",
        "future_preservation_guaranteed": False,
        "bitorder": "little",
    }


def policy_masks(frame, policy):
    """Return selected clause masks and their OR, with all padding bits zero.

    Frames must contain trustworthy, strictly prior feature measurements. A
    later frame may use a previously frozen policy; its cutoff cannot move back.
    """
    cutoff, _, digest = _identity(policy)
    clauses = _clauses(policy, policy.get("clauses"))
    if policy.get("condition_ids") != [clause["id"] for clause in clauses]:
        raise ValueError("Selected condition IDs differ from the policy clauses")
    if any(clause["historical_count"] != 0 or clause["opportunities"] == 0 for clause in clauses):
        raise ValueError("Policy contains a nonzero-loss or unknown condition")
    if not isinstance(frame, dict):
        raise ValueError("Frame must be a dictionary")
    target = _integer(frame.get("round", frame.get("round_num")), "frame round", 1)
    if frame.get("round_num", target) != target or target <= cutoff:
        raise ValueError("Frame round disagrees with itself or uses target/future policy evidence")
    if target == cutoff + 1 and frame.get("history_sha256", digest) != digest:
        raise ValueError("Frame history differs from the same-cutoff policy history")
    packed = catalog_api.masks(frame, {"train_until": cutoff, "conditions": clauses})
    values = frame["values"]
    count = len(np.asarray(next(iter(values.values()))))
    if frame.get("candidate_count", count) != count or ("candidates" in frame and len(frame["candidates"]) != count):
        raise ValueError("Candidate count differs from the feature arrays")
    remainder = count % 8
    if remainder and np.any(packed[:, -1] & np.uint8(255 ^ ((1 << remainder) - 1))):
        raise ValueError("Packed masks contain nonzero candidate padding bits")
    joint = np.bitwise_or.reduce(packed, axis=0, initial=np.uint8(0))
    return packed, joint


def contributions(packed):
    """Count each clause alone, added in input order, and uniquely necessary.

    Input is the two-dimensional uint8 output of ``policy_masks`` (or equivalent
    zero-padded little-bit-order masks). Packed bytes alone do not encode a true
    candidate count; callers supplying other arrays must zero their padding.
    Exclusive removal is the number restored by removing only that clause.
    """
    packed = np.asarray(packed)
    if packed.ndim != 2 or packed.dtype != np.uint8:
        raise ValueError("Packed masks must be a two-dimensional uint8 array")
    union = np.zeros(packed.shape[1], dtype=np.uint8)
    shared = np.zeros_like(union)
    result = []
    for row in packed:
        result.append(
            {
                "standalone_removed": int(POPCOUNT[row].sum(dtype=np.int64)),
                "sequential_added_removed": int(POPCOUNT[row & ~union].sum(dtype=np.int64)),
                "exclusive_removed": 0,
            }
        )
        shared |= union & row
        union |= row
    for row, item in zip(packed, result):
        item["exclusive_removed"] = int(POPCOUNT[row & ~shared].sum(dtype=np.int64))
    return result
