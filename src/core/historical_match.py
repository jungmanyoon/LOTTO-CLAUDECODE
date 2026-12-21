"""Chronological draw overlap statistics and bounded candidate lookup.

A draw's maximum overlap is measured only against earlier draws. Frequencies
for a rule that excludes ``>= k`` use the same cumulative event. Neither those
observed frequencies nor candidate removal fractions are future probabilities.
"""

from dataclasses import dataclass
from itertools import combinations
import logging
import math
from numbers import Integral, Real
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


_SUBSET_POSITIONS = {size: tuple(combinations(range(6), size)) for size in range(1, 7)}
_CHOOSE = np.asarray([[math.comb(number, size) for size in range(7)] for number in range(45)], dtype=np.int32)


def normalize_tickets(numbers) -> np.ndarray:
    """Accept six integers or comma-separated strings per row; sort and validate."""
    if not isinstance(numbers, np.ndarray):
        try:
            numbers = list(numbers)
        except TypeError as error:
            raise ValueError("Tickets must form an N by 6 integer array") from error
        if not numbers:
            return np.empty((0, 6), dtype=np.int16)
        if isinstance(numbers[0], str):
            try:
                numbers = [[int(value.strip()) for value in row.split(",")] for row in numbers]
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError("Every historical ticket must contain six integer numbers") from error
        else:
            try:
                numbers = [list(row) for row in numbers]
            except TypeError as error:
                raise ValueError("Tickets must form an N by 6 integer array") from error
            if any(isinstance(value, (bool, np.bool_)) for row in numbers for value in row):
                raise ValueError("Ticket numbers must be integers, not booleans")
    try:
        array = np.asarray(numbers)
    except (TypeError, ValueError) as error:
        raise ValueError("Tickets must form an N by 6 integer array") from error
    if array.size == 0 and array.shape in {(0,), (0, 6)}:
        return np.empty((0, 6), dtype=np.int16)
    if array.ndim != 2 or array.shape[1] != 6 or array.dtype.kind not in "iu":
        raise ValueError("Tickets must form an N by 6 integer array")
    if np.any((array < 1) | (array > 45)):
        raise ValueError("Ticket numbers must be between 1 and 45")
    array = np.sort(array.astype(np.int16), axis=1)
    if np.any(np.diff(array, axis=1) == 0):
        raise ValueError("A ticket must contain six distinct numbers")
    return array


def _ordered_history(numbers, round_ids):
    tickets = normalize_tickets(numbers)
    explicit = round_ids is not None
    if not explicit:
        return tickets, tuple(range(1, len(tickets) + 1)), False
    identifiers = list(round_ids)
    if len(identifiers) != len(tickets):
        raise ValueError("round_ids and historical tickets must have the same length")
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1 for value in identifiers):
        raise ValueError("Round identifiers must be positive integers")
    identifiers = [int(value) for value in identifiers]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Historical round identifiers must be unique")
    order = np.argsort(identifiers, kind="stable")
    return tickets[order], tuple(identifiers[index] for index in order), True


@dataclass(frozen=True)
class HistoricalMatchPair:
    """An exact matching pair; identifiers are positions if round IDs were absent."""

    earlier_round: int
    later_round: int
    shared_numbers: Tuple[int, ...]


@dataclass(frozen=True)
class HistoricalMatchAnalysis:
    """Counts use distinct target draws; pair counts are separately identified."""

    round_ids: Tuple[int, ...]
    numbers: np.ndarray
    max_matches: np.ndarray
    exact_max_counts: Dict[int, int]
    at_least_counts: Dict[int, int]
    exact_any_counts: Dict[int, int]
    pair_counts: Dict[int, int]
    matching_pairs: Dict[int, Tuple[HistoricalMatchPair, ...]]
    has_explicit_round_ids: bool

    @property
    def total_draws(self):
        return len(self.round_ids)

    @property
    def comparable_draws(self):
        return max(0, self.total_draws - 1)

    def percentages(self, kind="at_least", denominator="all"):
        """Return percentages, with the all-draw or comparable-draw denominator.

        The first draw has maximum -1 and contributes to no occurrence category.
        It is included in ``all`` only for the requested descriptive percentage.
        """
        count_names = {
            "at_least": self.at_least_counts,
            "exact_max": self.exact_max_counts,
            "exact_any": self.exact_any_counts,
        }
        if kind not in count_names or denominator not in ("all", "comparable"):
            raise ValueError("Use kind at_least/exact_max/exact_any and denominator all/comparable")
        size = self.total_draws if denominator == "all" else self.comparable_draws
        return {k: count / size * 100 if size else 0.0 for k, count in count_names[kind].items()}


def analyze_historical_matches(numbers, round_ids: Optional[Sequence[int]] = None) -> HistoricalMatchAnalysis:
    """Compute exact and cumulative draw counts, with no self or future matches.

    Explicit round IDs determine chronological ordering. Without IDs, caller
    order is chronological and labels are input positions rather than real rounds.
    """
    tickets, identifiers, explicit = _ordered_history(numbers, round_ids)
    count = len(tickets)
    membership = np.zeros((count, 45), dtype=np.uint8)
    membership[np.arange(count)[:, None], tickets - 1] = 1
    maxima = np.full(count, -1, dtype=np.int8)
    exact_any = np.zeros(7, dtype=np.int64)
    pair_counts = np.zeros(7, dtype=np.int64)
    pairs = {5: [], 6: []}
    for index in range(1, count):
        # One vector per target avoids allocating an N by N pair matrix.
        overlaps = membership[:index] @ membership[index]
        maxima[index] = overlaps.max()
        histogram = np.bincount(overlaps, minlength=7)
        pair_counts += histogram
        exact_any += histogram > 0
        for matched in (5, 6):
            for earlier in np.flatnonzero(overlaps == matched):
                shared = tuple(int(value) for value in np.intersect1d(tickets[index], tickets[earlier]))
                pairs[matched].append(HistoricalMatchPair(identifiers[earlier], identifiers[index], shared))
    histogram = np.bincount(maxima[maxima >= 0], minlength=7)
    tickets.flags.writeable = False
    maxima.flags.writeable = False
    return HistoricalMatchAnalysis(
        round_ids=identifiers,
        numbers=tickets,
        max_matches=maxima,
        exact_max_counts={k: int(histogram[k]) for k in range(7)},
        at_least_counts={k: int(histogram[k:].sum()) for k in range(7)},
        exact_any_counts={k: int(exact_any[k]) for k in range(7)},
        pair_counts={k: int(pair_counts[k]) for k in range(7)},
        matching_pairs={k: tuple(values) for k, values in pairs.items()},
        has_explicit_round_ids=explicit,
    )


def log_match_analysis(analysis, logger=None):
    """Describe matching draws and their actual identities, never random tickets."""
    logger = logger or logging.getLogger(__name__)
    logger.info(
        "[회차 기준 매치 분석] 전체 %d회, 과거 비교 가능 %d회, 첫 입력 회차는 비교 이력 없음",
        analysis.total_draws,
        analysis.comparable_draws,
    )
    if not analysis.has_explicit_round_ids:
        logger.info("[매치 회차 표시] 실제 회차 ID 미제공: 아래 번호는 과거순 입력 위치이며 실제 회차가 아님")
    exact_all = analysis.percentages("exact_max", "all")
    exact_comparable = analysis.percentages("exact_max", "comparable")
    for size in range(7):
        logger.info(
            "  과거 전체와 최대 %d개 일치: %d회 (전체 회차 대비 %.6f%%, 비교 가능 회차 대비 %.6f%%)",
            size,
            analysis.exact_max_counts[size],
            exact_all[size],
            exact_comparable[size],
        )
    cumulative_all = analysis.percentages("at_least", "all")
    cumulative_comparable = analysis.percentages("at_least", "comparable")
    for size in range(3, 7):
        logger.info(
            "  과거 어느 회차와 %d개 이상 일치: %d회 (전체 회차 대비 %.6f%%, 비교 가능 회차 대비 %.6f%%)",
            size,
            analysis.at_least_counts[size],
            cumulative_all[size],
            cumulative_comparable[size],
        )
    for size in (5, 6):
        pairs = analysis.matching_pairs[size]
        logger.info(
            "[정확히 %d개 일치 회차 목록] 후행 회차 %d회, 비교 쌍 %d쌍",
            size,
            analysis.exact_any_counts[size],
            len(pairs),
        )
        for pair in pairs:
            if analysis.has_explicit_round_ids:
                earlier = f"{pair.earlier_round}회차"
                later = f"{pair.later_round}회차"
            else:
                earlier = f"입력 {pair.earlier_round}번"
                later = f"입력 {pair.later_round}번"
            logger.info("  %s ↔ %s | 공통 번호: %s", earlier, later, ", ".join(map(str, pair.shared_numbers)))
        if not pairs:
            logger.info("  해당 일치 회차 없음")


def cumulative_match_percentages(exact_max_distribution):
    """Convert disjoint maximum categories into rates for ``maximum >= k``."""
    distribution = {}
    for raw_key, value in exact_max_distribution.items():
        try:
            key = int(raw_key)
        except (TypeError, ValueError) as error:
            raise ValueError("Maximum match categories must be integers 0 through 6") from error
        if isinstance(raw_key, bool) or key != raw_key and str(key) != raw_key or key not in range(7):
            raise ValueError("Maximum match categories must be integers 0 through 6")
        if key in distribution:
            raise ValueError("Maximum match categories must not be duplicated")
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError("Maximum match percentages must be finite and nonnegative")
        distribution[key] = float(value)
    if sum(distribution.values()) > 100.0000001:
        raise ValueError("Disjoint maximum match percentages cannot exceed 100 percent")
    return {k: sum(distribution.get(j, 0.0) for j in range(k, 7)) for k in range(7)}


def select_match_threshold(exact_max_distribution, occurrence_percent):
    """Choose a cumulative >=3..6 rule, or 7 for no exclusion.

    An empty/no-comparison distribution disables the rule. Zero observed events
    in a nonempty history may be proposed here; joint validation must still decide
    whether such a rule is suitable for use.
    """
    if (
        isinstance(occurrence_percent, bool)
        or not isinstance(occurrence_percent, Real)
        or not math.isfinite(occurrence_percent)
        or not 0 <= occurrence_percent <= 100
    ):
        raise ValueError("Occurrence cutoff must be a finite percentage between 0 and 100")
    cumulative = cumulative_match_percentages(exact_max_distribution)
    if cumulative[0] == 0:
        return 7
    return next((k for k in range(3, 7) if cumulative[k] <= occurrence_percent), 7)


def _colex_rank(tickets, positions):
    result = np.zeros(len(tickets), dtype=np.int32)
    for size, column in enumerate(positions, start=1):
        result += _CHOOSE[tickets[:, column] - 1, size]
    return result


class HistoricalMatchIndex:
    """Exact subset lookup for candidate overlaps; tables use about 9.6 MB.

    No operational files or caches are accessed. Build once for a historical
    cutoff and query candidate batches. For a growing replay reference, the
    caller can also update existing maxima directly using each new draw.
    """

    def __init__(self, history):
        tickets = normalize_tickets(history)
        self.history_count = len(tickets)
        self._presence = {size: np.zeros(math.comb(45, size), dtype=bool) for size in range(1, 7)}
        self._add_tickets(tickets)

    def _add_tickets(self, tickets):
        for size, positions in _SUBSET_POSITIONS.items():
            for subset in positions:
                self._presence[size][_colex_rank(tickets, subset)] = True

    def add_draw(self, ticket):
        """Append one observed draw AFTER evaluating that draw's hidden target."""
        tickets = normalize_tickets([ticket])
        self._add_tickets(tickets)
        self.history_count += 1

    @property
    def lookup_bytes(self):
        return sum(table.nbytes for table in self._presence.values())

    def maximum_matches(self, candidates, minimum=3, batch_size=100000):
        """Maximum overlap; values below minimum are the bucket ``minimum - 1``.

        ``minimum=3`` is sufficient and exact for all >=3..6 exclusion rules.
        Use ``minimum=1`` when distinct exact zero/one/two categories are needed.
        """
        if isinstance(minimum, bool) or not isinstance(minimum, Integral) or not 1 <= minimum <= 6:
            raise ValueError("Minimum match category must be an integer between 1 and 6")
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        tickets = normalize_tickets(candidates)
        result = np.full(len(tickets), minimum - 1, dtype=np.int8)
        for start in range(0, len(tickets), batch_size):
            stop = start + batch_size
            block = tickets[start:stop]
            maxima = result[start:stop]
            for size in range(6, minimum - 1, -1):
                pending = np.flatnonzero(maxima == minimum - 1)
                if not len(pending):
                    break
                unresolved = block[pending]
                matched = np.zeros(len(pending), dtype=bool)
                for positions in _SUBSET_POSITIONS[size]:
                    matched |= self._presence[size][_colex_rank(unresolved, positions)]
                maxima[pending[matched]] = size
        return result

    def passes(self, candidates, exclude_at_least):
        """Return the pass mask; threshold 7 explicitly means no exclusion."""
        if (
            isinstance(exclude_at_least, bool)
            or not isinstance(exclude_at_least, Integral)
            or not 3 <= exclude_at_least <= 7
        ):
            raise ValueError("Exclude-at-least must be an integer from 3 to 7")
        if exclude_at_least == 7:
            return np.ones(len(normalize_tickets(candidates)), dtype=bool)
        return self.maximum_matches(candidates) < exclude_at_least
