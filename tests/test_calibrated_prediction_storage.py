"""Unknown probability must survive storage and winning-result rendering."""

import json

import pytest

from src.core.prediction_tracker import PredictionTracker
from src.core.result_checker import ResultChecker

pytestmark = pytest.mark.unit


def test_calibrated_prediction_keeps_unknown_confidence_in_database_and_backup(tmp_path):
    tracker = PredictionTracker(tmp_path / "predictions.db")
    prediction = {
        "numbers": [1, 2, 3, 4, 5, 6],
        "confidence": None,
        "source": "HistoricalFilter-Calibrated-ml",
        "characteristics": {"calibrated_selection": {"train_until": 1206}},
    }
    assert tracker.save_predictions(1207, [prediction])
    assert tracker.get_predictions(1207)[0]["confidence"] is None
    saved = json.loads(next(tmp_path.glob("*/week_1207.json")).read_text(encoding="utf-8"))
    assert saved["predictions"][0]["confidence"] is None
    assert saved["predictions"][0]["characteristics"] == prediction["characteristics"]


def test_compaction_leaves_other_characteristics_unchanged(tmp_path):
    """옛 방식 특성과 dict 가 아닌 값은 손대지 않는다."""
    from src.core.prediction_tracker import compact_characteristics

    plain = {"sum": 120, "odd_count": 3, "pattern": {"low": 2}}
    assert compact_characteristics(plain) == plain
    assert compact_characteristics({}) == {}
    assert compact_characteristics(None) is None
    uniform = {"calibrated_selection": {"train_until": 9, "models": None}}
    assert compact_characteristics(uniform) == uniform
    # uniform 방식(모델 없음)도 고정 설명문은 빼고 모델 칸은 None 그대로 둔다.
    noted = {"calibrated_selection": {"train_until": 9, "models": None, "tie_priority": "note", "blend": "note"}}
    assert compact_characteristics(noted) == uniform


def test_compaction_keeps_a_differing_inner_portfolio_and_updates_are_compact(tmp_path):
    from src.core.prediction_tracker import compact_characteristics

    inner = {"ticket_count": 5, "probability": 0.2, "scope": "current_batch", "method": "x", "four_plus": {"probability": 0.01, "method": "y"}}
    outer = {"ticket_count": 5, "probability": 0.1, "scope": "current_batch"}
    record = {
        "portfolio_probability": outer,
        "calibrated_selection": {"portfolio_probability": inner, "blend": "note", "train_until": 9},
    }
    compact = compact_characteristics(record)
    assert compact["calibrated_selection"] == {
        "portfolio_probability": {"ticket_count": 5, "probability": 0.2, "scope": "current_batch", "four_plus": {"probability": 0.01}},
        "train_until": 9,
    }
    assert record["calibrated_selection"]["blend"] == "note"

    tracker = PredictionTracker(tmp_path / "predictions.db")
    assert tracker.save_predictions(10, [{"numbers": [1, 2, 3, 4, 5, 6], "characteristics": {}}])
    row_id = tracker.get_predictions(10)[0]["id"]
    tracker.update_characteristics(row_id, record)
    assert tracker.get_predictions(10)[0]["characteristics"] == compact


def test_unknown_confidence_renders_in_winning_report():
    checker = ResultChecker(None, None)
    result = {
        "set_number": 1,
        "predicted_numbers": [1, 2, 3, 20, 21, 22],
        "match_count": 3,
        "rank": 5,
        "prize": 5000,
        "source": "HistoricalFilter-Calibrated-ml",
        "confidence": None,
    }
    report = checker.generate_detailed_report(
        1207,
        [1, 2, 3, 4, 5, 6],
        7,
        [result],
        {i: int(i == 5) for i in range(6)},
        {i: int(i == 3) for i in range(7)},
        5000,
    )
    assert "미제공" in report
    assert "HistoricalFilter-Calibrated-ml" in report
