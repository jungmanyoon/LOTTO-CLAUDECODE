# -*- coding: utf-8 -*-
"""주간 ML 신호의 저장과 읽기. 다른 회차 것이나 깨진 파일을 쓰지 않는지 확인한다."""

import json
import logging

import numpy as np
import pytest

from src.core.weekly_signal import load_weekly_signal, save_weekly_signal


def test_signal_round_trips_only_for_its_own_round(tmp_path):
    path = tmp_path / "ml_signal.json"
    assert load_weekly_signal(1256, path) is None
    signal = np.linspace(-1, 1, 45)
    save_weekly_signal(1256, signal, path)
    np.testing.assert_array_equal(load_weekly_signal(1256, path), signal)
    assert load_weekly_signal(1257, path) is None
    assert [p.name for p in tmp_path.iterdir()] == ["ml_signal.json"]


@pytest.mark.parametrize("signal", [[1.0] * 44, [float("nan")] + [1.0] * 44, None])
def test_invalid_signal_is_never_written(tmp_path, signal):
    path = tmp_path / "ml_signal.json"
    save_weekly_signal(1256, [1.0] * 45, path)
    with pytest.raises((TypeError, ValueError)):
        save_weekly_signal(1257, signal, path)
    assert load_weekly_signal(1256, path) is not None


@pytest.mark.parametrize("content", ["{", "[]", "{}", json.dumps({"round": 1256, "signal": [1, 2]})])
def test_damaged_file_is_ignored_with_a_warning(tmp_path, caplog, content):
    path = tmp_path / "ml_signal.json"
    path.write_text(content, encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert load_weekly_signal(1256, path) is None
    assert "ML 신호" in caplog.text
