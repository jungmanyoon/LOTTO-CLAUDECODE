"""Complete explicit clauses over the existing feature inventory, without a baseline.

Numeric boundaries and observed repetition lengths are frozen from calibration
history. Frequencies are descriptions, never selection instructions or future
probabilities. Packed mask iteration keeps the full catalog available to search
without allocating a conditions-by-candidates boolean matrix.
"""

from collections import Counter
from numbers import Real

import numpy as np

from src.core.automatic_thresholds import _repeat_state
from src.core.discrete_filter_conditions import (
    _CANONICAL,
    _digest,
    _family,
    _feature_data,
    _history_digest,
    _integer,
    _observed,
    _prior_history,
    _scalar,
)
from src.core.historical_filter_features import _as_combinations
from src.core.legacy_occurrence_patterns import LEGACY_FEATURE_DESCRIPTIONS, LEGACY_FEATURE_KINDS, LEGACY_NAMES
from src.core.occurrence_patterns import CATEGORICAL, DESCRIPTIONS, NAMES, TEMPORAL_NAMES


STREAK_FEATURE = "max_streak_extension"
AGE_FEATURES = ("number_age_min", "number_age_max", "number_age_sum")
FREQUENCY_FEATURES = tuple(f"recent{window}_occurrence_sum" for window in (5, 10, 20))
NEW_FEATURES = (STREAK_FEATURE,) + AGE_FEATURES + FREQUENCY_FEATURES
RAW_FEATURES = tuple(NAMES) + tuple(LEGACY_NAMES) + NEW_FEATURES
CANONICAL_FEATURES = tuple(sorted({_CANONICAL.get(name, name) for name in RAW_FEATURES}))
REPEATED_FEATURES = frozenset(
    {_CANONICAL.get(name, name) for name in CATEGORICAL}
    | {_CANONICAL.get(name, name) for name, kind in LEGACY_FEATURE_KINDS.items() if kind == "categorical"}
    | {STREAK_FEATURE}
)
MAX_MASK_BYTES = 256 * 1024**2
OPERATORS = {"eq", "le", "ge", "lt", "gt", "not_in"}


def _streak_history(parsed):
    """Track streaks and whether every number's exact streak is known after gaps.

    At a missing draw, zero is a lower bound, not evidence of absence. Until each
    number has subsequently been absent, the feature is conservatively unavailable.
    Round 1 is the actual beginning of the drawing process and needs no earlier row."""
    streaks = np.zeros(46, dtype=np.int32)
    exact = np.ones(46, dtype=bool)
    values = np.zeros(len(parsed), dtype=np.int32)
    known = np.zeros(len(parsed), dtype=bool)
    previous = None
    for index, (number, ticket) in enumerate(parsed):
        if (previous is None and number != 1) or (previous is not None and number != previous + 1):
            streaks[:] = 0
            exact[1:] = False
        values[index] = int(streaks[ticket].max()) + 1
        known[index] = bool(exact[1:].all())
        present = np.zeros(46, dtype=bool)
        present[ticket] = True
        streaks[present] += 1
        streaks[~present] = 0
        exact[~present] = True
        previous = number
    return values, known, streaks, bool(exact[1:].all())


def _history_features(parsed):
    _, observations, known, kinds, families = _observed(parsed)
    values, available, _, _ = _streak_history(parsed)
    observations[STREAK_FEATURE] = values
    known[STREAK_FEATURE] = available
    kinds[STREAK_FEATURE] = "tail"
    families[STREAK_FEATURE] = "extended:max_streak_extension"
    extra_values, extra_known, _, _ = _additional_history(parsed)
    observations.update(extra_values)
    known.update(extra_known)
    for name in AGE_FEATURES + FREQUENCY_FEATURES:
        kinds[name] = "tail"
        families[name] = "extended:temporal_ages" if name in AGE_FEATURES else "extended:temporal_frequency"
    return observations, known, kinds, families


def _additional_history(parsed):
    """Measure age/frequency before each draw, returning the final causal lookups."""
    last_seen = np.zeros(46, dtype=np.int32)
    segment = []
    values = {name: np.zeros(len(parsed), dtype=np.int32) for name in AGE_FEATURES + FREQUENCY_FEATURES}
    known = {name: np.zeros(len(parsed), dtype=bool) for name in values}
    previous = None
    for index, (number, ticket) in enumerate(parsed):
        if previous is not None and number != previous + 1:
            last_seen[:] = 0
            segment = []
        age_known = bool((last_seen[1:] > 0).all())
        if age_known:
            ages = number - last_seen[ticket]
            for name, result in zip(AGE_FEATURES, (ages.min(), ages.max(), ages.sum())):
                values[name][index] = result
                known[name][index] = True
        for window, name in zip((5, 10, 20), FREQUENCY_FEATURES):
            if len(segment) >= window:
                frequencies = np.bincount(np.asarray(segment[-window:]).ravel(), minlength=46)
                values[name][index] = frequencies[ticket].sum()
                known[name][index] = True
        segment.append(ticket)
        # Only the latest 20 draws are needed; ages have an independent lookup.
        if len(segment) > 20:
            segment.pop(0)
        last_seen[ticket] = number
        previous = number
    return values, known, last_seen, segment


def _domain(feature):
    """Exact attainable count domains; unbounded/continuous features return None.

    Domain membership is independent of historical frequencies. The complex AC,
    geometric-triple and IQR domains have independent exhaustive witness checks in
    the accompanying audit; simple bounds follow from six distinct numbers 1..45."""
    if feature == "history_max_match":
        return list(range(7))
    if feature in {"ac_value", "legacy_ac_value"}:
        return list(range(11))
    if feature == "geometric_triples":
        return [0, 1, 2, 3, 4, 6]
    if feature == "legacy_outlier_count":
        return [0, 1, 2]
    if feature == "legacy_geometric_max":
        return [0, 2, 3, 4, 5, 6]
    if feature.startswith("legacy_fixed_step_"):
        return list(range(1, min(6, 44 // int(feature.rsplit("_", 1)[1]) + 1) + 1))
    if feature in {"distinct_last_digits"}:
        return list(range(2, 7))
    if feature in {"max_same_last_digit", "legacy_same_last_digit_max", "section10_distinct"}:
        return list(range(1, 6))
    if feature in {"max_consecutive", "legacy_consecutive_max"}:
        return list(range(1, 7))
    if feature in {
        "max_section_occupancy",
        "section15_max",
        "residue3_max",
        "residue4_max",
        "legacy_section_max",
        "legacy_quadrant_max",
        "max_arithmetic_length",
        "legacy_arithmetic_max",
    }:
        return list(range(2, 7))
    if feature == "adjacent_pairs":
        return list(range(6))
    if feature == "mirror_pairs":
        return list(range(4))
    if feature in {"section_5", "legacy_ten_section_5"}:
        return list(range(6))
    if (
        feature in {"odd_count", "prime_count", "low_count", "max_multiple_count", "square_count", "legacy_prime_count"}
        or feature in TEMPORAL_NAMES
        or feature.startswith(("multiple_", "legacy_multiple_", "section_", "legacy_ten_section_"))
    ):
        return list(range(7))
    return None


def _description(feature):
    additions = {
        "number_age_min": "후보 번호의 직전 등장 이후 경과 회차 최솟값",
        "number_age_max": "후보 번호의 직전 등장 이후 경과 회차 최댓값",
        "number_age_sum": "후보 6개 번호의 직전 등장 이후 경과 회차 합계",
        **{f"recent{window}_occurrence_sum": f"직전 연속 {window}회에서 후보 6개 번호가 등장한 총 횟수" for window in (5, 10, 20)},
    }
    if feature in additions:
        return additions[feature]
    if feature == STREAK_FEATURE:
        return "이번 조합의 번호 중 직전 회차부터 이어지는 최장 연속 출현 횟수; 이번 회차 포함"
    return DESCRIPTIONS.get(feature, LEGACY_FEATURE_DESCRIPTIONS.get(feature, feature))


def _predicate(values, op, value):
    if op == "not_in":
        return ~np.isin(values, value)
    if op == "eq":
        return values == value
    if op == "le":
        return values <= value
    if op == "ge":
        return values >= value
    if op == "lt":
        return values < value
    if op == "gt":
        return values > value
    raise ValueError("Unknown condition operator")


def build_catalog(prior_rows, round_num=None):
    """Return a JSON-serializable full inventory with a per-feature/family ledger.

    All finite categorical values have equality and cumulative conditions. Numeric
    tails contain both inclusive directions at *every* observed unique boundary,
    plus strict outside-history bounds. Exact-repeat lengths include 1..4, all
    observed lengths, and the first length beyond each value's observed maximum.
    There is no family quota, loss cutoff, implicit exclusion, or outcome screening."""
    parsed, target = _prior_history(prior_rows, round_num)
    observations, known, kinds, families = _history_features(parsed)
    rounds = [number for number, _ in parsed]
    checksum = _history_digest(parsed)
    aliases = {}
    for feature in RAW_FEATURES:
        aliases.setdefault(_CANONICAL.get(feature, feature), []).append(feature)
    conditions, ledger, seen = [], [], set()

    def add(feature, op, value, count, denominator, *, context=None, role="single"):
        semantic = {"feature": feature, "op": op, "value": value, "context": context}
        identity = _digest(semantic)
        if identity in seen:
            return
        seen.add(identity)
        conditions.append(
            {
                "id": f"{feature}:{op}:{identity[:20]}",
                **semantic,
                "family": _family(feature, families),
                "name": f"{_description(feature)} {op} {value}"
                + (f" | 직전 정확히 {context['length']}회 연속" if context else ""),
                "kind": "repeat" if context else kinds[feature],
                "role": role,
                "history_count": len(parsed),
                "historical_count": int(count),
                "opportunities": int(denominator),
                "percent": 100 * count / denominator if denominator else None,
                "evidence": "observed_history" if denominator else "unknown_opportunity",
                "rate_interpretation": "Calibration occurrence frequency, not future probability",
                "train_until": target - 1,
                "history_sha256": checksum,
                "aliases": sorted(aliases[feature]),
                "source_families": sorted({families[name] for name in aliases[feature]}),
            }
        )

    for feature in CANONICAL_FEATURES:
        data = observations[feature]
        available = known[feature]
        observed = data[available]
        unique = [_scalar(value) for value in np.unique(observed)]
        domain = _domain(feature)
        if domain is not None and any(value not in domain for value in unique):
            raise ValueError(f"Observed {feature} value is outside its physical domain")
        start = len(conditions)
        if domain is not None:
            for value in domain:
                for op in ("eq", "le", "ge"):
                    add(feature, op, value, int(_predicate(observed, op, value).sum()), len(observed))
            add(feature, "not_in", unique, 0, len(observed), role="unseen_category")
        elif unique:
            add(feature, "lt", unique[0], 0, len(observed), role="outside_history")
            add(feature, "gt", unique[-1], 0, len(observed), role="outside_history")
            for value in unique:
                for op in ("le", "ge"):
                    add(feature, op, value, int(_predicate(observed, op, value).sum()), len(observed))
        if kinds[feature] == "categorical" or feature == STREAK_FEATURE:
            opportunities, successes, last, current_length = _repeat_state(data, available, rounds)
            for value in domain if domain is not None else unique:
                observed_lengths = {length for category, length in opportunities if category == value}
                if last == value and available[-1]:
                    observed_lengths.add(current_length)
                maximum = max(observed_lengths, default=0)
                lengths = sorted({1, 2, 3, 4, *observed_lengths, maximum + 1})
                for length in lengths:
                    context = {"kind": "exact_run", "value": value, "length": length}
                    add(
                        feature,
                        "eq",
                        value,
                        successes[value, length],
                        opportunities[value, length],
                        context=context,
                        role="extend_exact_run",
                    )
        ledger.append(
            {
                "feature": feature,
                "family": _family(feature, families),
                "description": _description(feature),
                "kind": kinds[feature],
                "aliases": sorted(aliases[feature]),
                "alias_transforms": {
                    name: "6 - canonical_value"
                    if name in {"legacy_even_count", "legacy_multiple_2"}
                    else "canonical_value"
                    for name in aliases[feature]
                },
                "source_families": sorted({families[name] for name in aliases[feature]}),
                "physical_domain": domain,
                "domain_semantics": "finite attainable counts"
                if domain is not None
                else "all observed numeric boundaries",
                "observed_unique_values": unique,
                "observed_draws": int(available.sum()),
                "unknown_draws": int((~available).sum()),
                "condition_start": start,
                "condition_count": len(conditions) - start,
                "covered": len(conditions) > start,
                "coverage_note": "All generated clauses remain available; no family quota or loss screen"
                if len(conditions) > start
                else "No observed numerical boundary; context is unavailable, not a zero event",
            }
        )
    family_ledger = []
    for family in sorted(set(families.values())):
        members = [name for name in RAW_FEATURES if families[name] == family]
        canonicals = sorted({_CANONICAL.get(name, name) for name in members})
        family_ledger.append(
            {
                "source_family": family,
                "raw_features": members,
                "canonical_features": canonicals,
                "condition_count": sum(row["condition_count"] for row in ledger if row["feature"] in canonicals),
                "all_features_accounted_for": all(name in CANONICAL_FEATURES for name in canonicals),
            }
        )
    return {
        "schema_version": 1,
        "round_num": target,
        "train_until": target - 1,
        "history_count": len(parsed),
        "history_sha256": checksum,
        "conditions": conditions,
        "coverage_ledger": ledger,
        "family_ledger": family_ledger,
        "aliases": aliases,
        "counts": {
            "conditions": len(conditions),
            "raw_features": len(RAW_FEATURES),
            "canonical_features": len(CANONICAL_FEATURES),
            "source_families": len(family_ledger),
            "canonical_families": len({row["family"] for row in ledger}),
            "by_kind": dict(Counter(row["kind"] for row in conditions)),
        },
        "selection": "No conditions selected implicitly; union only explicitly selected masks",
        "boundary_policy": "Every observed unique numeric boundary, frozen before prediction",
        "repeat_policy": "Exact prior run: lengths 1..4, observed lengths, and observed maximum plus one",
        "alias_policy": "Only exact match identity and odd/even complement; other correlated features retained",
        "match_value_note": "Exact 0..6 values use legacy_match_max, replacing cached extended <3 sentinel 2",
        "streak_note": "Number streak counts include candidate draw; missing-history uncertainty is unavailable",
        "age_note": (
            "Target round minus last seen round; available only once all 45 last occurrences are known after gaps"
        ),
        "frequency_note": (
            "Sum of number occurrence counts over strictly prior consecutive 5/10/20 draws, not union overlap"
        ),
        "bitorder": "little",
    }


def augment_frame(frame, prior_rows):
    """Copy a causal cached frame, computing missing feature arrays only.

    The caller must validate stored frame hashes before loading. Feature arrays are
    trusted measurements from that validated cache; arbitrary supplied measurements
    cannot be proven causal from their numeric values alone. The old base_allowed
    array is deliberately removed, so it cannot silently become a mandatory filter."""
    if not isinstance(frame, dict):
        raise ValueError("Frame must be a dictionary")
    target = frame.get("round", frame.get("round_num"))
    parsed, target = _prior_history(prior_rows, target)
    if frame.get("train_until", target - 1) != target - 1:
        raise ValueError("Frame training cutoff differs from target")
    checksum = _history_digest(parsed)
    if frame.get("history_sha256", checksum) != checksum:
        raise ValueError("Frame history identity differs from supplied history")
    candidates = _as_combinations(frame.get("candidates"))
    values = dict(frame.get("values", {}))
    availability = dict(frame.get("availability", {}))
    runs = dict(frame.get("current_runs", {}))
    missing = set(RAW_FEATURES) - set(NEW_FEATURES) - set(values)
    if missing:
        _, extra, extra_available = _feature_data(candidates, parsed, sorted(missing))
        values.update(extra)
        availability.update(extra_available)
    # Both history observation streams are exact; only extended candidate cache
    # compresses <3 to 2. Restore the exact value from its already-cached alias.
    values["history_max_match"] = values["legacy_match_max"]
    availability["history_max_match"] = availability["legacy_match_max"]
    streak_data, streak_known, streaks, streak_available = _streak_history(parsed)
    if STREAK_FEATURE not in values:
        values[STREAK_FEATURE] = streaks[candidates].max(axis=1) + 1
    availability[STREAK_FEATURE] = streak_available
    rounds = [number for number, _ in parsed]
    _, _, last, length = _repeat_state(streak_data, streak_known, rounds)
    runs[STREAK_FEATURE] = [_scalar(last), length] if streak_known[-1] else [None, 0]
    _, _, last_seen, segment = _additional_history(parsed)
    age_known = bool((last_seen[1:] > 0).all())
    ages = target - last_seen[candidates]
    for name, computed in zip(AGE_FEATURES, (ages.min(axis=1), ages.max(axis=1), ages.sum(axis=1))):
        if name not in values:
            values[name] = computed if age_known else np.zeros(len(candidates), dtype=np.int32)
        availability[name] = age_known
    for window, name in zip((5, 10, 20), FREQUENCY_FEATURES):
        availability[name] = len(segment) >= window
        if name not in values:
            frequencies = np.bincount(np.asarray(segment[-window:], dtype=int).ravel(), minlength=46)
            values[name] = frequencies[candidates].sum(axis=1)
    required_runs = REPEATED_FEATURES - set(runs)
    if required_runs:
        observations, known, kinds, _ = _history_features(parsed)
        for name in required_runs:
            if kinds[name] == "categorical":
                _, _, last, length = _repeat_state(observations[name], known[name], rounds)
                runs[name] = [_scalar(last), length] if known[name][-1] else [None, 0]
    for name in RAW_FEATURES:
        data = np.asarray(values[name])
        if data.ndim != 1 or len(data) != len(candidates) or not np.issubdtype(data.dtype, np.number):
            raise ValueError(f"Invalid cached feature array: {name}")
        if not np.isfinite(data).all() or not isinstance(availability.get(name), (bool, np.bool_)):
            raise ValueError(f"Invalid cached feature availability/value: {name}")
    output = {key: value for key, value in frame.items() if key != "base_allowed"}
    output.update(
        {
            "round": target,
            "round_num": target,
            "train_until": target - 1,
            "history_count": len(parsed),
            "history_sha256": checksum,
            "candidate_count": len(candidates),
            "values": values,
            "availability": availability,
            "current_runs": runs,
            "missing_features_computed": sorted(missing | (set(NEW_FEATURES) - set(frame.get("values", {})))),
            "implicit_baseline": False,
        }
    )
    return output


def _validate(frame, catalog):
    target = _integer(frame.get("round", frame.get("round_num")), "frame round")
    if frame.get("train_until", target - 1) != target - 1:
        raise ValueError("Frame has a different training cutoff")
    if isinstance(catalog, dict):
        if _integer(catalog.get("train_until"), "catalog train_until") >= target:
            raise ValueError("Catalog was learned from target or future labels")
        clauses = catalog.get("conditions")
    else:
        clauses = catalog
    if not isinstance(clauses, (list, tuple)):
        raise ValueError("Catalog must contain a list of conditions")
    values, availability = frame.get("values", {}), frame.get("availability", {})
    if not values:
        raise ValueError("Frame feature arrays are required")
    count = len(np.asarray(next(iter(values.values()))))
    ids, checked = set(), set()
    for clause in clauses:
        if not isinstance(clause, dict) or _integer(clause.get("train_until"), "clause train_until") >= target:
            raise ValueError("Clause was learned from target or future labels")
        identifier = clause.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("Condition IDs must be unique nonempty strings")
        ids.add(identifier)
        name, op = clause.get("feature"), clause.get("op")
        if name not in values or name not in availability or op not in OPERATORS:
            raise ValueError("Unknown feature, availability, or operator")
        if name not in checked:
            data = np.asarray(values[name])
            if data.ndim != 1 or len(data) != count:
                raise ValueError("Feature arrays must have equal one-dimensional lengths")
            if not np.issubdtype(data.dtype, np.number) or not np.isfinite(data).all():
                raise ValueError("Feature values must be finite numeric arrays")
            if not isinstance(availability[name], (bool, np.bool_)):
                raise ValueError("Availability must be boolean")
            checked.add(name)
        boundary = clause.get("value")
        sequence = boundary if op == "not_in" else [boundary]
        if not isinstance(sequence, (list, tuple)) or any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value)
            for value in sequence
        ):
            raise ValueError("Condition boundaries must be finite numbers")
        context = clause.get("context")
        if context is not None:
            if (
                not isinstance(context, dict)
                or context.get("kind") != "exact_run"
                or op != "eq"
                or context.get("value") != boundary
            ):
                raise ValueError("Invalid exact-run condition")
            _integer(context.get("length"), "exact-run length")
            if name not in frame.get("current_runs", {}):
                raise ValueError("Exact-run condition requires explicit current context")
            current = frame["current_runs"][name]
            if not isinstance(current, (tuple, list)) or len(current) != 2:
                raise ValueError("Current run must contain value and length")
            run_value, run_length = current
            _integer(run_length, "current run length", 0)
            if (run_value is None) != (run_length == 0) or (
                run_value is not None
                and (
                    isinstance(run_value, (bool, np.bool_))
                    or not isinstance(run_value, Real)
                    or not np.isfinite(run_value)
                )
            ):
                raise ValueError("Current run must be an exact known run or [None, 0]")
    return clauses, count


def iter_masks(frame, catalog, *, batch_size=128, packed=True):
    """Yield (first_condition_index, exclusion_masks), preserving catalog order.

    Packed arrays have dtype uint8, shape (batch, ceil(N/8)), little bit order and
    zero padding. The final byte's high padding bits never represent candidates.
    An empty catalog yields no batches and excludes nothing."""
    batch_size = _integer(batch_size, "batch_size")
    if not isinstance(packed, bool):
        raise ValueError("packed must be boolean")
    clauses, count = _validate(frame, catalog)
    for start in range(0, len(clauses), batch_size):
        end = start + batch_size
        batch = clauses[start:end]
        result = np.zeros((len(batch), count), dtype=bool)
        for index, clause in enumerate(batch):
            name = clause["feature"]
            if not frame["availability"][name]:
                continue
            context = clause.get("context")
            if context and tuple(frame["current_runs"][name]) != (context["value"], context["length"]):
                continue
            result[index] = _predicate(np.asarray(frame["values"][name]), clause["op"], clause["value"])
        yield start, np.packbits(result, axis=1, bitorder="little") if packed else result


def masks(frame, catalog, *, packed=True, max_mask_bytes=MAX_MASK_BYTES):
    """Collect masks only within a declared memory budget; never truncate clauses."""
    clauses, count = _validate(frame, catalog)
    if not isinstance(packed, bool):
        raise ValueError("packed must be boolean")
    width = (count + 7) // 8 if packed else count
    if len(clauses) * width > _integer(max_mask_bytes, "max_mask_bytes"):
        raise ValueError("Mask matrix exceeds budget; use iter_masks for the complete catalog")
    result = np.empty((len(clauses), width), dtype=np.uint8 if packed else bool)
    for start, batch in iter_masks(frame, clauses, packed=packed):
        end = start + len(batch)
        result[start:end] = batch
    return result
