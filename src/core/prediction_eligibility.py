"""Read-only eligibility checks for predictions made before lottery sales close.

New predictions carry an explicit UTC offset. Historical CURRENT_TIMESTAMP values
are UTC; historical localtime values have no reliable timezone provenance and are
excluded from performance claims until that provenance is supplied.
"""

from datetime import datetime, time, timedelta, timezone
from pathlib import Path
import sqlite3
from typing import Mapping, Optional


KST = timezone(timedelta(hours=9))


def legacy_prediction_timezone(conn: sqlite3.Connection) -> Optional[str]:
    """Identify only an unambiguous historical SQLite UTC timestamp default."""
    for column in conn.execute("PRAGMA table_info(predictions)"):
        if column[1] == "prediction_date":
            default = str(column[4] or "").lower().replace(" ", "")
            while default.startswith("(") and default.endswith(")"):
                default = default[1:-1]
            if default in {"current_timestamp", "datetime('now')", 'datetime("now")'}:
                return "UTC"
    return None


def classify_prediction_timestamp(timestamp: str, draw_date: str, naive_timezone: Optional[str] = "UTC") -> str:
    """Return eligibility for a prediction strictly before 20:00 KST on draw day.

    A missing draw date means results are pending. Missing, malformed, or timezone
    ambiguous prediction dates never count as evidence of forecasting ability.
    """
    if not draw_date:
        return "missing_draw_date"
    if not isinstance(timestamp, str) or not ("T" in timestamp or " " in timestamp):
        return "invalid_timestamp"
    try:
        day = datetime.fromisoformat(str(draw_date)).date()
        instant = datetime.fromisoformat(str(timestamp))
    except (TypeError, ValueError):
        return "invalid_timestamp"
    if instant.tzinfo is None:
        if naive_timezone != "UTC":
            return "ambiguous_timezone"
        instant = instant.replace(tzinfo=timezone.utc)
    cutoff = datetime.combine(day, time(20, 0), tzinfo=KST)
    return "eligible" if instant < cutoff else "after_cutoff"


def load_eligible_predictions(
    db_path,
    draw_dates: Mapping[int, str],
    *,
    evaluated_only: bool = False,
    round_num: Optional[int] = None,
) -> dict:
    """Read eligible, excluded, and pending records without modifying either DB.

    ``numbers`` is a list of integers; stored result fields are nullable. If old
    result rows are duplicated, use the latest row for each prediction exactly
    once. Callers auditing accuracy should recompute matches from draw numbers.
    """
    output = {"eligible": [], "excluded": [], "pending": [], "legacy_timezone": None}
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        output["legacy_timezone"] = legacy_prediction_timezone(conn)
        has_results = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='prediction_results'"
        ).fetchone()
        query = "SELECT p.*"
        if has_results:
            query += ", r.match_count, r.rank, r.prize_amount, r.bonus_match, r.id AS result_id"
        else:
            query += ", NULL AS match_count, NULL AS rank, NULL AS prize_amount, NULL AS bonus_match, NULL AS result_id"
        query += " FROM predictions p"
        if has_results:
            query += """ LEFT JOIN prediction_results r ON r.id = (
                SELECT MAX(latest.id) FROM prediction_results latest
                WHERE latest.prediction_id = p.id AND latest.round = p.round
            )"""
        params = []
        if round_num is not None:
            query += " WHERE p.round = ?"
            params.append(round_num)
        query += " ORDER BY p.round, p.id"
        for row in conn.execute(query, params):
            record = dict(row)
            if evaluated_only and record["result_id"] is None:
                continue
            try:
                numbers = [int(n) for n in record["numbers"].split(",")]
                valid_numbers = len(numbers) == 6 and len(set(numbers)) == 6 and all(1 <= n <= 45 for n in numbers)
            except (AttributeError, TypeError, ValueError):
                numbers, valid_numbers = [], False
            record["numbers"] = numbers
            status = classify_prediction_timestamp(
                record.get("prediction_date"), draw_dates.get(record["round"]), output["legacy_timezone"]
            )
            if not valid_numbers:
                status = "invalid_numbers"
            record["eligibility"] = status
            bucket = "eligible" if status == "eligible" else "pending" if status == "missing_draw_date" else "excluded"
            output[bucket].append(record)
    return output
