"""Values used by the 19 registered legacy lottery filters, without their cutoffs.

This module reproduces the original filters' numeric inputs to their predicates.
It does not call their database/optimizer wrappers, copy their configuration, or
claim that learning new occurrence cutoffs reproduces the old filter decisions.
In particular, SectionFilter's unconditional all-six guard is not a feature.
Continuous values remain continuous: callers must use tail/range rules, never
interpret an unseen exact floating-point value as an unseen categorical pattern.
"""

from numbers import Integral, Real

import numpy as np

from src.core.historical_match import HistoricalMatchIndex, analyze_historical_matches, normalize_tickets


LEGACY_FAMILIES = {
    "match": ("legacy_match_max",),
    "odd_even": ("legacy_odd_count", "legacy_even_count"),
    "consecutive": ("legacy_consecutive_max", "legacy_min_gap"),
    "sum_range": ("legacy_sum",),
    "fixed_step": tuple(f"legacy_fixed_step_{step}" for step in range(2, 45)),
    "last_digit": ("legacy_same_last_digit_max",),
    "max_gap": ("legacy_max_gap",),
    "section": ("legacy_section_max",),
    "average": ("legacy_average",),
    "multiple": tuple(f"legacy_multiple_{base}" for base in (2, 3, 4, 5)),
    "ten_section": tuple(f"legacy_ten_section_{section}" for section in range(1, 6)),
    "arithmetic_sequence": ("legacy_arithmetic_max",),
    "geometric_sequence": ("legacy_geometric_max",),
    "prime_composite": ("legacy_prime_count",),
    "digit_sum": ("legacy_digit_sum", "legacy_digit_sum_range"),
    "dispersion": (
        "legacy_std_dev",
        "legacy_variance",
        "legacy_dispersion_min_gap",
        "legacy_dispersion_max_gap",
        "legacy_avg_gap",
    ),
    "outlier_detection": ("legacy_outlier_count",),
    "balanced_quadrant": ("legacy_quadrant_max",),
    "ac_value": ("legacy_ac_value",),
}
LEGACY_NAMES = tuple(name for group in LEGACY_FAMILIES.values() for name in group)
_TAIL_NAMES = frozenset(
    {
        "legacy_match_max",
        "legacy_min_gap",
        "legacy_sum",
        "legacy_max_gap",
        "legacy_average",
        "legacy_digit_sum",
        "legacy_digit_sum_range",
        *LEGACY_FAMILIES["dispersion"],
    }
)
LEGACY_FEATURE_KINDS = {name: "tail" if name in _TAIL_NAMES else "categorical" for name in LEGACY_NAMES}
LEGACY_FEATURE_DESCRIPTIONS = {
    "legacy_match_max": "Maximum overlap with strictly prior winning draws; no prior history is -1/unknown.",
    "legacy_odd_count": "Odd count; OddEvenFilter tests both odd and even counts against its excluded list.",
    "legacy_even_count": "Even count, exactly 6 minus odd count.",
    "legacy_consecutive_max": "Longest run with difference 1; original rejects >= max_consecutive.",
    "legacy_min_gap": "Smallest adjacent gap; ConsecutiveFilter also requires >= min_gap.",
    "legacy_sum": "Integer sum of six numbers; original accepts inclusive min_sum/max_sum.",
    "legacy_same_last_digit_max": "Largest count of one last digit; original rejects >= min_same_last_digits.",
    "legacy_max_gap": "Largest adjacent sorted gap; original accepts <= max_allowed_gap.",
    "legacy_section_max": "Maximum occupancy of 1..15, 16..30, 31..45 (three sections).",
    "legacy_average": "Mean using the original float32 array reduction; inclusive interval, no rounding.",
    "legacy_arithmetic_max": "Longest arithmetic subsequence, minimum 2; all positive differences allowed.",
    "legacy_geometric_max": "Original integer-ratio sequence length: 0 if no qualifying pair, otherwise >=2.",
    "legacy_prime_count": "Count of primes in 1..45; 1 is not prime.",
    "legacy_digit_sum": "Sum of each number's decimal digit sum.",
    "legacy_digit_sum_range": "Largest minus smallest per-number decimal digit sum.",
    "legacy_std_dev": "Population standard deviation of the six numbers, float64, ddof=0.",
    "legacy_variance": "Population variance of the six numbers, float64, ddof=0.",
    "legacy_dispersion_min_gap": "DispersionFilter's minimum adjacent gap, active only if configured.",
    "legacy_dispersion_max_gap": "DispersionFilter's maximum adjacent gap, active only if configured.",
    "legacy_avg_gap": "DispersionFilter's mean of five adjacent gaps, float64.",
    "legacy_outlier_count": "Count outside per-ticket linear Q1/Q3 IQR fences; multiplier is an explicit parameter.",
    "legacy_quadrant_max": "Maximum occupancy of 1..11, 12..22, 23..33, 34..45.",
    "legacy_ac_value": "Number of distinct positive pair differences minus 5.",
}
LEGACY_FEATURE_DESCRIPTIONS.update(
    {
        f"legacy_fixed_step_{step}": f"Longest sequence at fixed gap {step}; 1 means no matching pair."
        for step in range(2, 45)
    }
)
LEGACY_FEATURE_DESCRIPTIONS.update(
    {
        f"legacy_multiple_{base}": f"Count divisible by {base}; original tests an inclusive count interval."
        for base in (2, 3, 4, 5)
    }
)
LEGACY_FEATURE_DESCRIPTIONS.update(
    {
        f"legacy_ten_section_{section}": f"Count in {1 + 10 * (section - 1)}..{min(10 * section, 45)}."
        for section in range(1, 6)
    }
)
LEGACY_SEMANTIC_NOTES = {
    "scope": "19 non-ML registry families; older references to 16 omit outlier, quadrant and AC additions.",
    "activation": "All available family values are exposed; the old YAML enabled flags are not activation instructions.",
    "section": "Adaptive analysis uses 15 sections of width 3, while actual SectionFilter uses 3 sections of width 15. "
    "This extractor follows apply; its unconditional rejection of all 6 in one section is not imposed here.",
    "continuous": "Legacy analysis rounds average and standard deviation and bins sums, but apply uses raw values. "
    "Raw values here require tail/range occurrence rules, not exact-value categorical exclusions.",
    "fixed_step": "Every physically possible configured step 2..44 is represented, not merely existence of one pair. "
    "This exposes more step values than the current YAML; steps >=45 cannot match distinct 1..45 numbers.",
    "multiple": "Bases 2..5 cover adaptive analysis and current YAML; arbitrary custom bases are not exposed.",
    "geometric": "Only integer ratios, as in apply. The generic a*c=b*b triple-count feature is not equivalent.",
    "prime_composite": "The original keep predicate is membership in valid_counts OR membership in its min/max range.",
    "dispersion": "Values are available even for optional bounds absent from the old criteria; extraction does not enable them.",
    "outlier_detection": "Default IQR multiplier 1.0 follows adaptive re-analysis; current YAML stores 1.5. "
    "A caller reproducing YAML-only filtering must explicitly pass 1.5.",
    "match": "Candidate values use the supplied prior history. First historical draw is unknown, not a zero-match event.",
}
_PRIMES = np.asarray([number in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43) for number in range(46)])


def _names(names):
    if names is None:
        return LEGACY_NAMES
    if isinstance(names, str):
        raise ValueError("names must be a sequence of legacy feature names")
    selected = tuple(names)
    if any(not isinstance(name, str) or name not in LEGACY_FEATURE_KINDS for name in selected):
        raise ValueError("Unknown legacy feature name")
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate legacy feature names")
    return selected


def _parse_history(history):
    """Accept (round, ticket[, bonus]) rows or N by 6 rows in supplied time order."""
    rows = list(history)
    if not rows:
        return []
    if isinstance(rows[0], str) or len(rows[0]) == 6:
        tickets = normalize_tickets(rows)
        return [(i + 1, row) for i, row in enumerate(tickets)]
    if any(len(row) not in (2, 3) for row in rows):
        raise ValueError("History must contain tickets or (round, ticket[, bonus]) records")
    ids = [row[0] for row in rows]
    if any(isinstance(rnd, (bool, np.bool_)) or not isinstance(rnd, Integral) or rnd < 1 for rnd in ids):
        raise ValueError("Round identifiers must be positive integers")
    if len(set(ids)) != len(ids):
        raise ValueError("Round identifiers must be unique")
    tickets = normalize_tickets([row[1] for row in rows])
    order = np.argsort(ids, kind="stable")
    return [(int(ids[i]), tickets[i]) for i in order]


def _arithmetic_lengths(tickets):
    """Dynamic program over the same sorted subsequences as the original helper."""
    lengths = {}
    for i in range(4, -1, -1):
        for j in range(i + 1, 6):
            current = np.full(len(tickets), 2, dtype=np.int8)
            difference = tickets[:, j] - tickets[:, i]
            for k in range(j + 1, 6):
                equal = tickets[:, k] - tickets[:, j] == difference
                current = np.maximum(current, np.where(equal, lengths[j, k] + 1, 2))
            lengths[i, j] = current
    return lengths


def legacy_pattern_values(combos, prior_history, names=None, *, match_index=None, iqr_multiplier=1.0):
    """Return requested 1D raw legacy values; use chunks for large candidate pools.

    ``prior_history`` contains only draws known before these candidates' target
    round. A prebuilt HistoricalMatchIndex avoids rebuilding it for each chunk.
    The extractor performs no database access and never mutates caller inputs.
    """
    selected = _names(names)
    tickets = normalize_tickets(combos)
    wanted, output = set(selected), {}
    if not selected:
        return output
    if isinstance(iqr_multiplier, (bool, np.bool_)) or not isinstance(iqr_multiplier, Real):
        raise ValueError("iqr_multiplier must be a positive finite number")
    if not np.isfinite(iqr_multiplier) or iqr_multiplier <= 0:
        raise ValueError("iqr_multiplier must be a positive finite number")
    n = len(tickets)

    def put(name, value):
        if name in wanted:
            output[name] = value

    if wanted.intersection(LEGACY_FAMILIES["odd_even"]):
        odds = (tickets % 2 == 1).sum(axis=1)
        put("legacy_odd_count", odds)
        put("legacy_even_count", 6 - odds)
    if "legacy_sum" in wanted:
        output["legacy_sum"] = tickets.sum(axis=1)
    if "legacy_average" in wanted:
        output["legacy_average"] = tickets.astype(np.float32).mean(axis=1)
    gaps = np.diff(tickets, axis=1)
    for name in ("legacy_min_gap", "legacy_dispersion_min_gap"):
        if name in wanted:
            output[name] = gaps.min(axis=1)
    for name in ("legacy_max_gap", "legacy_dispersion_max_gap"):
        if name in wanted:
            output[name] = gaps.max(axis=1)
    if "legacy_avg_gap" in wanted:
        output["legacy_avg_gap"] = gaps.mean(axis=1)
    if "legacy_std_dev" in wanted:
        output["legacy_std_dev"] = tickets.std(axis=1)
    if "legacy_variance" in wanted:
        output["legacy_variance"] = tickets.var(axis=1)
    if "legacy_consecutive_max" in wanted:
        longest = current = np.ones(n, dtype=np.int8)
        for column in range(5):
            current = np.where(gaps[:, column] == 1, current + 1, 1)
            longest = np.maximum(longest, current)
        output["legacy_consecutive_max"] = longest
    if "legacy_same_last_digit_max" in wanted:
        digits = tickets % 10
        output["legacy_same_last_digit_max"] = np.maximum.reduce([(digits == d).sum(axis=1) for d in range(10)])
    if "legacy_section_max" in wanted:
        output["legacy_section_max"] = np.maximum.reduce(
            [((tickets >= low) & (tickets <= low + 14)).sum(axis=1) for low in (1, 16, 31)]
        )
    for base in (2, 3, 4, 5):
        name = f"legacy_multiple_{base}"
        if name in wanted:
            output[name] = (tickets % base == 0).sum(axis=1)
    for section in range(1, 6):
        name = f"legacy_ten_section_{section}"
        if name in wanted:
            output[name] = ((tickets >= 10 * section - 9) & (tickets <= 10 * section)).sum(axis=1)
    if "legacy_prime_count" in wanted:
        output["legacy_prime_count"] = _PRIMES[tickets].sum(axis=1)
    if wanted.intersection(LEGACY_FAMILIES["digit_sum"]):
        digit_sums = tickets // 10 + tickets % 10
        put("legacy_digit_sum", digit_sums.sum(axis=1))
        put("legacy_digit_sum_range", digit_sums.max(axis=1) - digit_sums.min(axis=1))
    fixed = wanted.intersection(LEGACY_FAMILIES["fixed_step"])
    if fixed or "legacy_arithmetic_max" in wanted:
        lengths = _arithmetic_lengths(tickets)
        put("legacy_arithmetic_max", np.maximum.reduce(list(lengths.values())))
        if fixed:
            lookup = np.ones((n, 45), dtype=np.int8)
            row_ids = np.arange(n)
            for (i, j), length in lengths.items():
                differences = tickets[:, j] - tickets[:, i]
                lookup[row_ids, differences] = np.maximum(lookup[row_ids, differences], length)
            for name in fixed:
                output[name] = lookup[:, int(name.rsplit("_", 1)[1])].copy()
    if "legacy_geometric_max" in wanted:
        longest = np.zeros(n, dtype=np.int8)
        for i in range(5):
            for j in range(i + 1, 6):
                valid = tickets[:, j] % tickets[:, i] == 0
                ratio = tickets[:, j] // tickets[:, i]
                current = np.full(n, 2, dtype=np.int8)
                last = tickets[:, j].copy()
                for k in range(j + 1, 6):
                    found = tickets[:, k] == last * ratio
                    current += found
                    last = np.where(found, tickets[:, k], last)
                longest = np.maximum(longest, np.where(valid, current, 0))
        output["legacy_geometric_max"] = longest
    if "legacy_outlier_count" in wanted:
        real = tickets.astype(np.float32)
        q1 = real[:, 1] + 0.25 * (real[:, 2] - real[:, 1])
        q3 = real[:, 3] + 0.75 * (real[:, 4] - real[:, 3])
        width = q3 - q1
        lo, hi = q1 - iqr_multiplier * width, q3 + iqr_multiplier * width
        output["legacy_outlier_count"] = ((real < lo[:, None]) | (real > hi[:, None])).sum(axis=1)
    if "legacy_quadrant_max" in wanted:
        output["legacy_quadrant_max"] = np.maximum.reduce(
            [((tickets >= lo) & (tickets <= hi)).sum(axis=1) for lo, hi in ((1, 11), (12, 22), (23, 33), (34, 45))]
        )
    if "legacy_ac_value" in wanted:
        differences = np.stack([tickets[:, j] - tickets[:, i] for i in range(5) for j in range(i + 1, 6)], axis=1)
        differences.sort(axis=1)
        output["legacy_ac_value"] = 1 + (np.diff(differences, axis=1) != 0).sum(axis=1) - 5
    if "legacy_match_max" in wanted:
        if match_index is None:
            prior = _parse_history(prior_history)
            match_index = HistoricalMatchIndex([row[1] for row in prior]) if prior else None
        if match_index is None or not match_index.history_count:
            output["legacy_match_max"] = np.full(n, -1, dtype=np.int8)
        else:
            output["legacy_match_max"] = match_index.maximum_matches(tickets, minimum=1)
    return {name: output[name] for name in selected}


def legacy_history_values(rows, names=None, *, iqr_multiplier=1.0):
    """Return (chronologically parsed rows, raw feature arrays, known masks).

    Supplied round IDs are retained and sorted; plain tickets use input-position
    IDs. Every match value uses strictly earlier rows, excluding the target itself.
    """
    selected = _names(names)
    parsed = _parse_history(rows)
    tickets = normalize_tickets([row[1] for row in parsed])
    static_names = [name for name in selected if name != "legacy_match_max"]
    values = legacy_pattern_values(tickets, (), static_names, iqr_multiplier=iqr_multiplier)
    known = {name: np.ones(len(parsed), dtype=bool) for name in selected}
    if "legacy_match_max" in selected:
        analysis = analyze_historical_matches(tickets, round_ids=[row[0] for row in parsed])
        values["legacy_match_max"] = analysis.max_matches.copy()
        known["legacy_match_max"] = values["legacy_match_max"] >= 0
    return parsed, {name: values[name] for name in selected}, known
