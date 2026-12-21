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
