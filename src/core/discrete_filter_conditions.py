"""Explicit exclusion clauses, with rates used for reporting rather than ticks.

Catalog boundaries are frozen from the supplied calibration prefix. Candidate
features and exact-run contexts are evaluated from each prediction's own prior
history. This changes the policy class; it is not a faster percentage sweep.
"""

import hashlib
import json
import math
from numbers import Integral, Real

import numpy as np

from src.core.automatic_thresholds import _candidate_values, _repeat_state
from src.core.historical_filter_features import _as_combinations, _history_rows
from src.core.occurrence_exclusion_policy import _clause_mask, _observations


TAIL_COUNTS = (0, 1, 2, 3, 5, 10, 20, 40, 60)
MATCH_ALIASES = frozenset({"history_max_match", "legacy_match_max"})
PARITY_ALIASES = frozenset({"odd_count", "legacy_odd_count", "legacy_even_count", "legacy_multiple_2"})
REPLACED_FEATURES = MATCH_ALIASES | PARITY_ALIASES
_CANONICAL = {name: "history_max_match" for name in MATCH_ALIASES}
_CANONICAL.update({name: "odd_count" for name in PARITY_ALIASES})
MAX_MASK_BYTES = 256 * 1024**2


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _scalar(value):
    return value.item() if isinstance(value, np.generic) else value


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _prior_history(rows, round_num):
    rows = list(rows)
    ids = []
    # Validate ALL identifiers before inspecting ANY number payload.
    for row in rows:
        if not isinstance(row, (tuple, list, np.ndarray)) or len(row) not in (2, 3):
            raise ValueError("History requires (round, numbers[, date]) records")
        ids.append(_integer(row[0], "history round"))
    if not ids:
        raise ValueError("Explicit conditions require prior draws")
    target = max(ids) + 1 if round_num is None else _integer(round_num, "round_num")
    if any(identifier >= target for identifier in ids):
        raise ValueError("Condition history contains target or future labels")
    if len(set(ids)) != len(ids):
        raise ValueError("History contains duplicate round IDs")
    if max(ids) != target - 1:
        raise ValueError("Condition context requires the immediately preceding draw")
    return _history_rows([(row[0], row[1], None) for row in rows]), target


def _observed(parsed):
    return _observations([(rnd, ticket, None) for rnd, ticket in parsed], "legacy_extended")


def _history_digest(parsed):
    return _digest([[rnd, ticket.astype(int).tolist()] for rnd, ticket in parsed])


def _feature_data(candidates, parsed, names):
    combos = _as_combinations(candidates)
    space = {"history": parsed, "specs": dict.fromkeys(names)}
    values, available = _candidate_values(combos, space)
    return combos, values, available


def condition_features(candidates, prior_rows, *, round_num=None):
    """Return (all 118 numeric arrays, context-availability mapping), prior only."""
    parsed, _ = _prior_history(prior_rows, round_num)
    _, observations, _, _, _ = _observed(parsed)
    _, values, available = _feature_data(candidates, parsed, observations)
    return values, available


def prepare_conditions(candidates, prior_rows, *, round_num=None):
    """Measure candidate/history features once for the baseline and all catalogs."""
    parsed, target = _prior_history(prior_rows, round_num)
    _, observations, known, kinds, families = _observed(parsed)
    combos, values, availability = _feature_data(candidates, parsed, observations)
    rounds = [rnd for rnd, _ in parsed]
    current_runs = {}
    for name, kind in kinds.items():
        if kind == "categorical":
            _, _, value, length = _repeat_state(observations[name], known[name], rounds)
            current_runs[name] = [_scalar(value), length] if known[name][-1] else [None, 0]
    return {
        "values": values,
        "availability": availability,
        "current_runs": current_runs,
        "observations": observations,
        "known": known,
        "kinds": kinds,
        "families": families,
        "rounds": rounds,
        "round_num": target,
        "history_count": len(parsed),
        "history_sha256": _history_digest(parsed),
        "candidate_sha256": hashlib.sha256(combos.tobytes()).hexdigest(),
        "candidate_count": len(combos),
    }


def _prepared(candidates, parsed, target, prepared):
    if prepared is None:
        return prepare_conditions(candidates, [(rnd, ticket) for rnd, ticket in parsed], round_num=target)
    combos = _as_combinations(candidates)
    if (
        prepared.get("round_num") != target
        or prepared.get("history_count") != len(parsed)
        or prepared.get("history_sha256") != _history_digest(parsed)
        or prepared.get("candidate_sha256") != hashlib.sha256(combos.tobytes()).hexdigest()
        or prepared.get("candidate_count") != len(combos)
    ):
        raise ValueError("Prepared condition features differ from the requested history or candidates")
    return prepared


def _clause(feature, op, value):
    result = {"feature": feature, "op": op}
    result["values" if op == "not_in" else "threshold"] = value
    return result


def _family(feature, families):
    if feature == "history_max_match":
        return "match"
    if feature == "odd_count":
        return "parity"
    return families[feature]


def _tail_clauses(observed, tail_counts):
    unique, counts = np.unique(observed, return_counts=True)
    output = [("lt", _scalar(unique[0])), ("gt", _scalar(unique[-1]))]
    prefix, suffix = counts.cumsum(), counts[::-1].cumsum()
    for bound in tail_counts:
        if not bound:
            continue
        low, high = np.flatnonzero(prefix <= bound), np.flatnonzero(suffix <= bound)
        if len(low):
            output.append(("le", _scalar(unique[int(low[-1])])))
        if len(high):
            output.append(("ge", _scalar(unique[len(unique) - 1 - int(high[-1])])))
    return list(dict.fromkeys(output))


def build_catalog(
    prior_rows,
    *,
    round_num=None,
    include_repeats=True,
    max_repeat_length=4,
    tail_counts=TAIL_COUNTS,
):
    """Freeze direct conditions from calibration history, with measured support.

    No percentage controls selection. Observed categorical values and the
    complement of that observed set are separate selectable clauses. Parity
    has all seven physically possible values, without the even aliases.
    Repetition clauses require an observed historical opportunity to be listed.
    """
    parsed, target = _prior_history(prior_rows, round_num)
    if not isinstance(include_repeats, bool):
        raise ValueError("include_repeats must be boolean")
    maximum = _integer(max_repeat_length, "max_repeat_length")
    if maximum > 4:
        raise ValueError("The planned exact-run catalog is limited to lengths 1..4")
    tail_counts = tuple(sorted({_integer(value, "tail count", 0) for value in tail_counts}))
    if not tail_counts:
        raise ValueError("tail_counts must not be empty")
    _, observations, known, kinds, families = _observed(parsed)
    rounds = [rnd for rnd, _ in parsed]
    history_sha256 = _history_digest(parsed)
    aliases = {}
    for name in observations:
        aliases.setdefault(_CANONICAL.get(name, name), []).append(name)
    catalog = []

    def add(feature, op, value, count, opportunities, context=None):
        semantic = {"feature": feature, "op": op, "value": value, "context": context}
        suffix = _digest(semantic)[:16]
        rate = count / opportunities if opportunities else None
        catalog.append(
            {
                "id": f"{feature}:{op}:{suffix}",
                "family": _family(feature, families),
                "name": f"{feature} {op} {value}" + (f" after exact run {context['length']}" if context else ""),
                **semantic,
                "aliases": sorted(aliases[feature]),
                "alias_transforms": {
                    name: "6 - canonical_value"
                    if name in {"legacy_even_count", "legacy_multiple_2"}
                    else "canonical_value"
                    for name in sorted(aliases[feature])
                },
                "source_families": sorted({families[name] for name in aliases[feature]}),
                "kind": "repeat" if context else kinds[feature],
                "history_count": len(parsed),
                "historical_count": int(count),
                "opportunities": int(opportunities),
                "percent": 100 * rate if rate is not None else None,
                "rate_interpretation": "Calibration occurrence frequency; not future winning probability",
                "train_until": target - 1,
                "history_sha256": history_sha256,
                "boundary_policy": "frozen_numeric_clause",
            }
        )

    for feature in sorted(aliases):
        data = observations[feature]
        observed = data[known[feature]]
        if feature == "history_max_match":
            for threshold in (6, 5, 4):
                add(feature, "ge", threshold, int((observed >= threshold).sum()), len(parsed))
            continue
        if not len(observed):
            continue
        unique = np.unique(observed)
        if kinds[feature] == "categorical":
            domain = range(7) if feature == "odd_count" else [_scalar(value) for value in unique]
            for value in domain:
                add(feature, "eq", value, int((observed == value).sum()), len(observed))
            if feature != "odd_count":
                add(feature, "not_in", [_scalar(value) for value in unique], 0, len(observed))
            if include_repeats:
                opportunities, successes, _, _ = _repeat_state(data, known[feature], rounds)
                for value in domain:
                    for length in range(1, maximum + 1):
                        key = value, length
                        if opportunities[key]:
                            add(
                                feature,
                                "eq",
                                value,
                                successes[key],
                                opportunities[key],
                                {"kind": "exact_run", "value": value, "length": length},
                            )
        else:
            for op, value in _tail_clauses(observed, tail_counts):
                hits = _clause_mask({feature: observed}, _clause(feature, op, value))
                add(feature, op, value, int(hits.sum()), len(observed))
    return catalog


def _validate_catalog(catalog, target):
    catalog = list(catalog)
    ids = []
    for condition in catalog:
        if not isinstance(condition, dict):
            raise ValueError("Catalog conditions must be objects")
        if _integer(condition.get("train_until"), "catalog train_until") >= target:
            raise ValueError("Catalog boundaries were learned from target or future labels")
        ids.append(condition.get("id"))
        if not isinstance(ids[-1], str) or not ids[-1]:
            raise ValueError("Catalog conditions require nonempty IDs")
        if condition.get("op") not in {"eq", "not_in", "lt", "le", "gt", "ge"}:
            raise ValueError("Unknown direct condition operator")
        value = condition.get("value")
        values = value if condition["op"] == "not_in" else [value]
        if not isinstance(values, (tuple, list)) or any(
            isinstance(item, bool) or not isinstance(item, Real) or not math.isfinite(item) for item in values
        ):
            raise ValueError("Direct condition boundaries must be finite numbers")
        context = condition.get("context")
        if context is not None:
            if not isinstance(context, dict) or context.get("kind") != "exact_run":
                raise ValueError("Unknown direct condition context")
            if condition["op"] != "eq" or context.get("value") != value:
                raise ValueError("Exact-run context must extend the same equality value")
            if _integer(context.get("length"), "exact-run length") > 4:
                raise ValueError("Exact-run length must be in 1..4")
    if len(set(ids)) != len(ids):
        raise ValueError("Catalog condition IDs must be unique")
    return catalog


def compile_masks_from_features(
    values, availability, catalog, *, round_num, current_runs=None, max_mask_bytes=MAX_MASK_BYTES
):
    """Evaluate frozen clauses on caller-supplied, already-causal feature arrays.

    Use prepare_conditions to produce these inputs. This lower-level API cannot
    prove the provenance of arbitrary arrays supplied by an external caller.
    """
    catalog = _validate_catalog(catalog, _integer(round_num, "round_num"))
    if not values:
        raise ValueError("Feature arrays are required, including for zero candidates")
    arrays = {name: np.asarray(data) for name, data in values.items()}
    if any(data.ndim != 1 for data in arrays.values()) or len({len(data) for data in arrays.values()}) != 1:
        raise ValueError("Feature arrays must be one-dimensional with equal lengths")
    names = {condition["feature"] for condition in catalog}
    if names - set(arrays) or names - set(availability):
        raise ValueError("Catalog refers to an unknown or missing feature")
    count = len(next(iter(arrays.values())))
    if len(catalog) * count > _integer(max_mask_bytes, "max_mask_bytes"):
        raise ValueError("Direct condition masks exceed the memory budget; no partial catalog is evaluated")
    result = np.zeros((len(catalog), count), dtype=bool)
    if not catalog or not count:
        return result
    current_runs = current_runs or {}
    for index, condition in enumerate(catalog):
        feature = condition["feature"]
        if not availability[feature]:
            continue
        context = condition.get("context")
        if context:
            if feature not in current_runs:
                raise ValueError("Exact-run clauses require an explicit current context")
            if tuple(current_runs[feature]) != (context["value"], context["length"]):
                continue
        result[index] = _clause_mask(arrays, _clause(feature, condition["op"], condition["value"]))
    return result


def compile_masks(candidates, prior_rows, catalog, *, round_num=None, max_mask_bytes=MAX_MASK_BYTES, prepared=None):
    """Return C by N exclusion masks; OR the selected rows after the baseline.

    Empty selection adds no exclusion. No unsupported future context is filled
    with zero, and no target outcome enters feature or context computation.
    """
    parsed, target = _prior_history(prior_rows, round_num)
    catalog = _validate_catalog(catalog, target)
    prepared = _prepared(candidates, parsed, target, prepared)
    return compile_masks_from_features(
        prepared["values"],
        prepared["availability"],
        catalog,
        round_num=target,
        current_runs=prepared["current_runs"],
        max_mask_bytes=max_mask_bytes,
    )


def baseline_mask(candidates, prior_rows, *, round_num=None, include_repeats=True, max_repeat_length=4, prepared=None):
    """Return dynamic old-zero exclusion union for all OTHER feature families.

    Both match aliases and all parity aliases are removed before OR union.
    Existing zero-opportunity repetition exclusions remain in this baseline and
    are labelled unknown-rate; the optional catalog does not invent such rules.
    """
    parsed, target = _prior_history(prior_rows, round_num)
    if not isinstance(include_repeats, bool):
        raise ValueError("include_repeats must be boolean")
    maximum = _integer(max_repeat_length, "max_repeat_length")
    if maximum > 4:
        raise ValueError("Exact-run length must be in 1..4")
    prepared = _prepared(candidates, parsed, target, prepared)
    observations, known = prepared["observations"], prepared["known"]
    kinds, families = prepared["kinds"], prepared["families"]
    names = sorted(set(observations) - REPLACED_FEATURES)
    values, available = prepared["values"], prepared["availability"]
    candidate_count = prepared["candidate_count"]
    rejected = np.zeros(candidate_count, dtype=bool)
    rules = []
    rounds = [rnd for rnd, _ in parsed]

    def add(feature, op, value, opportunities, *, context=None, active=True):
        active = bool(active and available[feature])
        mask = _clause_mask(values, _clause(feature, op, value)) if active else np.zeros(candidate_count, dtype=bool)
        rules.append(
            {
                "feature": feature,
                "family": families[feature],
                "op": op,
                "value": value,
                "context": context,
                "historical_count": 0,
                "opportunities": int(opportunities),
                "percent": 0.0 if opportunities else None,
                "active": active,
                "raw_removed": int(mask.sum()),
                "marginal_removed": int((mask & ~rejected).sum()),
            }
        )
        rejected[:] |= mask

    for feature in names:
        data = observations[feature]
        observed = data[known[feature]]
        if not len(observed):
            continue
        unique = np.unique(observed)
        if kinds[feature] != "categorical":
            add(feature, "lt", _scalar(unique[0]), len(observed))
            add(feature, "gt", _scalar(unique[-1]), len(observed))
            continue
        add(feature, "not_in", [_scalar(value) for value in unique], len(observed))
        if include_repeats:
            opportunities, successes, previous, run = _repeat_state(data, known[feature], rounds)
            for value in unique:
                value = _scalar(value)
                for length in range(1, maximum + 1):
                    if not successes[value, length]:
                        add(
                            feature,
                            "eq",
                            value,
                            opportunities[value, length],
                            context={"kind": "exact_run", "value": value, "length": length},
                            active=bool(known[feature][-1] and (previous, run) == (value, length)),
                        )
    return rejected, {
        "train_until": target - 1,
        "prediction_round": target,
        "history_count": len(parsed),
        "history_sha256": _history_digest(parsed),
        "removed_aliases": sorted(REPLACED_FEATURES),
        "rules": rules,
        "rejected": int(rejected.sum()),
        "retained": int((~rejected).sum()),
        "policy": "Dynamic zero-occurrence baseline excluding explicit match/parity features",
        "unknown_opportunity_active": sum(rule["active"] and not rule["opportunities"] for rule in rules),
    }
