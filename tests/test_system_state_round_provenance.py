"""State markers describe observed data and successfully completed work only."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.automation.auto_scheduler import AutoScheduler
from src.core.system_state_manager import SystemStateManager


@pytest.fixture
def state_manager(tmp_path, monkeypatch):
    path = tmp_path / "system_state.json"
    monkeypatch.setattr(SystemStateManager, "STATE_FILE", str(path))
    return SystemStateManager()


def set_markers(manager, data, pattern, filter_round, ml):
    manager.state.update(
        last_round=data,
        pattern_analysis_round=pattern,
        filter_update_round=filter_round,
        ml_cache_round=ml,
    )


@pytest.mark.parametrize(
    "data,pattern,filter_round,ml,db_round,needs_sync",
    [
        (1240, 1240, 1240, 1240, 1236, True),
        (1240, 1240, 1240, 1240, 1237, True),
        (1236, 1236, 1236, 1236, 1237, True),
        (1236, 1235, 1236, 1236, 1236, True),
        (1236, 1237, 1236, 1236, 1236, True),
        (1236, 1236, 1235, 1236, 1236, True),
        (1236, 1236, 1237, 1236, 1236, True),
        (1236, 1236, 1236, 1235, 1236, True),
        (1236, 1236, 1236, 1237, 1236, True),
        (1236, 1236, 1236, 1236, 1236, False),
    ],
)
def test_sync_checks_actual_database_in_both_directions(
    state_manager, data, pattern, filter_round, ml, db_round, needs_sync
):
    set_markers(state_manager, data, pattern, filter_round, ml)
    before = state_manager.state_file.read_bytes()
    assert state_manager.check_sync_needed(db_round) is needs_sync
    assert state_manager.state_file.read_bytes() == before
    assert state_manager.get_status()["sync_status"] == ("OUT_OF_SYNC" if needs_sync else "OK")


def test_observing_restored_database_invalidates_future_work_without_inventing_completion(state_manager):
    set_markers(state_manager, 1240, 1235, 1240, 1240)
    assert state_manager.observe_database_round(1236)
    stored = json.loads(state_manager.state_file.read_text(encoding="utf-8"))
    assert stored["last_round"] == 1236
    assert stored["pattern_analysis_round"] == 1235
    assert stored["filter_update_round"] == 0
    assert stored["ml_cache_round"] == 0
    assert state_manager.check_sync_needed(1236)


def test_default_update_records_data_only(state_manager):
    assert state_manager.update_state(1236)
    assert state_manager.get_last_round() == 1236
    assert [state_manager.get_component_round(name) for name in ("pattern", "filter", "ml")] == [0, 0, 0]


def test_completed_filter_does_not_mark_pattern_or_ml_ready(state_manager):
    assert state_manager.observe_database_round(1236)
    assert state_manager.update_state(1236, components=["filter"])
    assert state_manager.get_component_round("filter") == 1236
    assert state_manager.get_component_round("pattern") == 0
    assert state_manager.get_component_round("ml") == 0


def test_completion_cannot_be_ahead_of_observed_data(state_manager):
    assert state_manager.observe_database_round(1236)
    assert state_manager.update_state(1240, components=["filter"]) is False
    assert state_manager.get_component_round("filter") == 0


def test_stage_persistence_failure_does_not_change_in_memory_completion(state_manager, monkeypatch):
    assert state_manager.observe_database_round(1236)
    before = dict(state_manager.state)
    monkeypatch.setattr(state_manager, "_save_state", lambda state: False)
    assert state_manager.update_state(1236, components=["filter"]) is False
    assert state_manager.state == before


def test_data_persistence_failure_keeps_old_record_and_reports_unsynchronized(state_manager, monkeypatch):
    set_markers(state_manager, 1240, 1240, 1240, 1240)
    monkeypatch.setattr(state_manager, "_save_state", lambda state: False)
    assert state_manager.observe_database_round(1236) is False
    assert state_manager.get_last_round() == 1240
    assert state_manager.get_status()["sync_status"] == "OUT_OF_SYNC"


@pytest.mark.parametrize("value", [True, -1, 1236.5, "1236"])
def test_invalid_observed_round_is_rejected(state_manager, value):
    with pytest.raises(ValueError, match="nonnegative integer"):
        state_manager.observe_database_round(value)


def bare_scheduler(round_num=1236):
    scheduler = AutoScheduler.__new__(AutoScheduler)
    scheduler.db_manager = SimpleNamespace(
        get_last_round=lambda: round_num,
        get_numbers_with_bonus=lambda: [(round_num, (1, 2, 3, 4, 5, 6, 7))],
    )
    scheduler._pending_update_round = None
    return scheduler


def test_scheduler_policy_success_does_not_claim_ml_retraining(state_manager, monkeypatch):
    set_markers(state_manager, 1240, 1240, 1240, 1240)
    monkeypatch.setattr("src.core.system_state_manager.SystemStateManager", lambda: state_manager)
    scheduler = bare_scheduler()
    assert scheduler._update_system_state(1236)
    assert state_manager.get_last_round() == 1236
    assert state_manager.get_component_round("pattern") == 1236
    assert state_manager.get_component_round("filter") == 1236
    assert state_manager.get_component_round("ml") == 0


def test_scheduler_failed_state_save_keeps_policy_retry_pending(state_manager, monkeypatch):
    monkeypatch.setenv("LOTTO_POOL_MODE", "historical_filters")
    monkeypatch.setattr("src.core.system_state_manager.SystemStateManager", lambda: state_manager)
    monkeypatch.setattr(state_manager, "_save_state", lambda state: False)
    scheduler = bare_scheduler()
    scheduler._refresh_extremeness_k = Mock(return_value={"train_until": 1236})
    scheduler._invalidate_ml_cache = Mock()
    assert scheduler._trigger_update_chain(1236) is False
    assert scheduler._pending_update_round == 1236
    assert state_manager.get_component_round("filter") == 0


def test_scheduler_rejects_completion_for_missing_draw(state_manager, monkeypatch):
    monkeypatch.setattr("src.core.system_state_manager.SystemStateManager", lambda: state_manager)
    with pytest.raises(RuntimeError, match="absent"):
        bare_scheduler()._update_system_state(1240)


def test_pattern_failure_prevents_score_mode_chain_completion(monkeypatch):
    monkeypatch.setenv("LOTTO_POOL_MODE", "score")
    monkeypatch.setitem(
        sys.modules,
        "src.core.pattern_manager",
        SimpleNamespace(PatternManager=lambda db: SimpleNamespace(analyze_patterns=lambda rnd: False)),
    )
    scheduler = bare_scheduler()
    scheduler._trigger_filter_update = Mock()
    scheduler._refresh_extremeness_k = Mock()
    scheduler._update_system_state = Mock()
    assert scheduler._trigger_update_chain(1236) is False
    scheduler._trigger_filter_update.assert_not_called()
    scheduler._update_system_state.assert_not_called()
    assert scheduler._pending_update_round == 1236


@pytest.mark.parametrize("result", [{"error": "failed"}, {"pool_regenerated": False}, None])
def test_legacy_filter_failure_propagates(monkeypatch, result):
    monkeypatch.setitem(
        sys.modules,
        "src.core.integrated_filter_manager",
        SimpleNamespace(
            IntegratedFilterManager=lambda db, threshold: SimpleNamespace(update_filters_weekly=lambda rnd: result)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "src.core.threshold_manager",
        SimpleNamespace(get_threshold_manager=lambda: SimpleNamespace(get_threshold=lambda: 1.1)),
    )
    with pytest.raises(RuntimeError, match="Filter update"):
        bare_scheduler()._trigger_filter_update(1236)


def test_historical_update_never_rebuilds_legacy_snapshots(monkeypatch):
    monkeypatch.setenv("LOTTO_POOL_MODE", "historical_filters")
    scheduler = bare_scheduler()
    scheduler._trigger_pattern_reanalysis = Mock(side_effect=AssertionError("legacy analysis invoked"))
    scheduler._trigger_filter_update = Mock(side_effect=AssertionError("legacy snapshots rebuilt"))
    scheduler._invalidate_ml_cache = Mock()
    scheduler._refresh_extremeness_k = Mock(return_value={"train_until": 1236})
    scheduler._update_system_state = Mock(return_value=True)
    assert scheduler._trigger_update_chain(1236)
    scheduler._trigger_pattern_reanalysis.assert_not_called()
    scheduler._trigger_filter_update.assert_not_called()
    scheduler._update_system_state.assert_called_once_with(1236)
