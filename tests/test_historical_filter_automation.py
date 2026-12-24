"""Production strategy routing and successful-policy update ordering, offline."""

import sys
from datetime import datetime
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src.automation.auto_scheduler import AutoScheduler
from src.core.pool_prediction_factory import get_pool_mode, get_pool_predictor


pytestmark = pytest.mark.unit


def install_module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_factory_requires_explicit_historical_mode_and_preserves_kwargs(monkeypatch):
    monkeypatch.setenv("LOTTO_POOL_MODE", "historical_filters")
    constructor = Mock(return_value=object())
    install_module(monkeypatch, "src.core.historical_pool_predictor", HistoricalPoolPredictor=constructor)
    db = object()
    result = get_pool_predictor(db, cache_dir="temporary-cache", spread=0.25)
    assert result is constructor.return_value
    constructor.assert_called_once_with(db, cache_dir="temporary-cache", spread=0.25)


@pytest.mark.parametrize("explicit", [False, True])
def test_factory_defaults_to_the_extreme_removal_pool(monkeypatch, explicit):
    if explicit:
        monkeypatch.setenv("LOTTO_POOL_MODE", "score")
    else:
        monkeypatch.delenv("LOTTO_POOL_MODE", raising=False)
    constructor = Mock(return_value=object())
    install_module(monkeypatch, "src.core.extremeness_pool_predictor", ExtremenessPoolPredictor=constructor)
    db = object()
    assert get_pool_predictor(db, target_K=1234) is constructor.return_value
    constructor.assert_called_once_with(db, target_K=1234)


@pytest.mark.parametrize("mode", ["", "unknown", "historical", "score_typo"])
def test_invalid_strategy_never_silently_selects_another_mode(monkeypatch, mode):
    monkeypatch.setenv("LOTTO_POOL_MODE", mode)
    with pytest.raises(ValueError, match="LOTTO_POOL_MODE"):
        get_pool_mode()


def bare_scheduler():
    scheduler = AutoScheduler.__new__(AutoScheduler)
    scheduler._pending_update_round = None
    scheduler.db_manager = SimpleNamespace(get_last_round=lambda: 1000, get_latest_round=lambda: 1000)
    scheduler.callbacks = {
        name: Mock() for name in ("new_round_detected", "refilter_required", "optimization_complete")
    }
    scheduler.job_status = {
        name: {"last_run": None, "success": 0, "fail": 0}
        for name in ("check_new_round", "check_new_round_intensive", "weekly_optimization")
    }
    return scheduler


def test_scheduler_refreshes_newest_fingerprint_without_forcing(monkeypatch):
    monkeypatch.setenv("LOTTO_POOL_MODE", "historical_filters")
    policy = {"train_until": 1001, "fingerprint": "new-history", "rules": []}
    ensure = Mock(return_value=policy)
    constructor = Mock(return_value=SimpleNamespace(ensure=ensure))
    install_module(monkeypatch, "src.core.historical_filter_policy", HistoricalFilterPolicy=constructor)
    scheduler = bare_scheduler()
    # The callback round is not used as a stale training cutoff. ensure() reads
    # the newest history itself and reuses an unchanged fingerprint naturally.
    assert scheduler._refresh_extremeness_k(999) is policy
    constructor.assert_called_once_with(scheduler.db_manager)
    ensure.assert_called_once_with()


def test_scheduler_keeps_legacy_k_refresh_only_for_score_mode(monkeypatch):
    monkeypatch.setenv("LOTTO_POOL_MODE", "score")
    monkeypatch.setenv("LOTTO_SCORING_METHOD", "hybrid")
    refresh = Mock(return_value={"effective_target_K": 1234, "evidence": "weak", "round": 1000})
    # Patch the loaded package attribute as well as sys.modules, because the
    # production import uses `from src.core import extremeness_threshold_selector`.
    module = install_module(monkeypatch, "src.core.extremeness_threshold_selector", refresh_policy=refresh, load_policy=lambda: None)
    import src.core

    monkeypatch.setattr(src.core, "extremeness_threshold_selector", module, raising=False)
    scheduler = bare_scheduler()
    assert scheduler._refresh_extremeness_k(1000) is refresh.return_value
    refresh.assert_called_once_with(scheduler.db_manager)


def test_scheduler_compares_the_rare_limits_by_default(monkeypatch):
    from src.core import rare_patterns

    monkeypatch.delenv("LOTTO_POOL_MODE", raising=False)
    monkeypatch.delenv("LOTTO_SCORING_METHOD", raising=False)
    refresh = Mock(return_value={"round": 1000})
    monkeypatch.setattr(rare_patterns, "refresh", refresh)
    scheduler = bare_scheduler()
    assert scheduler._refresh_extremeness_k(1000) is refresh.return_value
    refresh.assert_called_once_with(scheduler.db_manager)


def test_update_chain_records_completion_only_after_policy_success(monkeypatch):
    monkeypatch.setenv("LOTTO_POOL_MODE", "historical_filters")
    scheduler = bare_scheduler()
    events = []
    scheduler._trigger_pattern_reanalysis = lambda rnd: events.append("patterns")
    scheduler._trigger_filter_update = lambda rnd: events.append("filters")
    scheduler._invalidate_ml_cache = lambda: events.append("ml")
    scheduler._refresh_extremeness_k = lambda rnd: events.append("policy")
    scheduler._update_system_state = lambda rnd: events.append("state")
    assert scheduler._trigger_update_chain(1001) is True
    assert events == ["ml", "policy", "state"]


def test_policy_failure_does_not_mark_chain_complete(monkeypatch, caplog):
    monkeypatch.setenv("LOTTO_POOL_MODE", "historical_filters")
    ensure = Mock(side_effect=ValueError("invalid draw history"))
    install_module(
        monkeypatch,
        "src.core.historical_filter_policy",
        HistoricalFilterPolicy=lambda db: SimpleNamespace(ensure=ensure),
    )
    scheduler = bare_scheduler()
    scheduler._trigger_pattern_reanalysis = Mock()
    scheduler._trigger_filter_update = Mock()
    scheduler._invalidate_ml_cache = Mock()
    scheduler._update_system_state = Mock()
    assert scheduler._trigger_update_chain(1001) is False
    scheduler._update_system_state.assert_not_called()
    assert "자동 업데이트 체인 완료" not in caplog.text


@pytest.mark.parametrize("method", ["_check_new_round", "_check_new_round_intensive"])
def test_new_round_job_stops_and_records_failure_when_policy_chain_fails(method):
    scheduler = bare_scheduler()
    scheduler._fetch_latest_round_from_web = Mock(return_value=1001)
    scheduler._fetch_and_save_new_round = Mock(return_value=True)
    scheduler._trigger_update_chain = Mock(return_value=False)
    scheduler._run_prediction_for_new_round = Mock()
    assert getattr(scheduler, method)() is False
    scheduler.callbacks["refilter_required"].assert_not_called()
    scheduler.callbacks["optimization_complete"].assert_not_called()
    scheduler._run_prediction_for_new_round.assert_not_called()
    assert scheduler.job_status[method.lstrip("_")]["fail"] == 1
    assert scheduler.job_status[method.lstrip("_")]["success"] == 0


def test_weekly_job_records_failure_when_policy_refresh_fails():
    scheduler = bare_scheduler()
    scheduler._cleanup_old_cache = Mock()
    scheduler._optimize_databases = Mock()
    scheduler._update_filter_criteria = Mock()
    scheduler._retrain_models = Mock()
    scheduler._refresh_extremeness_k = Mock(side_effect=ValueError("invalid policy"))
    scheduler._run_weekly_optimization()
    assert scheduler.job_status["weekly_optimization"]["fail"] == 1
    assert scheduler.job_status["weekly_optimization"]["success"] == 0
    scheduler.callbacks["optimization_complete"].assert_not_called()


def test_real_scheduler_tracks_intensive_poll_status(monkeypatch):
    monkeypatch.setattr(AutoScheduler, "_setup_schedule", lambda self: None)
    scheduler = AutoScheduler(db_manager=SimpleNamespace(get_last_round=lambda: 1000))
    assert scheduler._pending_update_round is None
    scheduler._update_job_status("check_new_round_intensive", False)
    assert scheduler.job_status["check_new_round_intensive"]["fail"] == 1
    assert scheduler.job_status["check_new_round_intensive"]["success"] == 0


@pytest.mark.parametrize("method", ["_check_new_round", "_check_new_round_intensive"])
def test_saved_draw_policy_failures_retry_same_db_round_until_success(method):
    scheduler = bare_scheduler()
    db_round = [1000]
    scheduler.db_manager.get_last_round = lambda: db_round[0]
    scheduler._fetch_latest_round_from_web = Mock(return_value=1001)

    def save_draw(round_num):
        db_round[0] = round_num
        return True

    scheduler._fetch_and_save_new_round = Mock(side_effect=save_draw)
    scheduler._trigger_pattern_reanalysis = Mock()
    scheduler._trigger_filter_update = Mock()
    scheduler._invalidate_ml_cache = Mock()
    scheduler._refresh_extremeness_k = Mock(side_effect=[ValueError("transient"), ValueError("retry"), {}])
    scheduler._update_system_state = Mock()
    scheduler._run_prediction_for_new_round = Mock()
    with patch("src.automation.auto_scheduler.datetime") as clock:
        clock.now.return_value = datetime(2026, 9, 5, 21, 0)
        for _ in range(2):
            assert getattr(scheduler, method)() is False
            assert scheduler._pending_update_round == 1001
            scheduler._update_system_state.assert_not_called()
            scheduler.callbacks["refilter_required"].assert_not_called()
            scheduler._run_prediction_for_new_round.assert_not_called()
        assert getattr(scheduler, method)() is True
    assert scheduler._pending_update_round is None
    scheduler._update_system_state.assert_called_once_with(1001)
    scheduler._fetch_latest_round_from_web.assert_called_once_with()
    scheduler._fetch_and_save_new_round.assert_called_once_with(1001)
    scheduler.callbacks["refilter_required"].assert_called_once_with("new_round", 1001)
    status = scheduler.job_status[method.lstrip("_")]
    assert status["fail"] == 2
    assert status["success"] == 1
    if method == "_check_new_round_intensive":
        scheduler._run_prediction_for_new_round.assert_called_once_with(1002)
        scheduler.callbacks["optimization_complete"].assert_called_once_with()


def test_pending_policy_retry_advances_to_newest_available_db_round():
    scheduler = bare_scheduler()
    scheduler._pending_update_round = 1001
    scheduler.db_manager.get_last_round = lambda: 1002
    scheduler._fetch_latest_round_from_web = Mock(side_effect=AssertionError("retry must not require another web poll"))
    scheduler._trigger_pattern_reanalysis = Mock()
    scheduler._trigger_filter_update = Mock()
    scheduler._invalidate_ml_cache = Mock()
    scheduler._refresh_extremeness_k = Mock(return_value={})
    scheduler._update_system_state = Mock()
    assert scheduler._check_new_round() is True
    scheduler._refresh_extremeness_k.assert_called_once_with(1002)
    scheduler._update_system_state.assert_called_once_with(1002)
    scheduler.callbacks["refilter_required"].assert_called_once_with("new_round", 1002)
    assert scheduler._pending_update_round is None


def test_intensive_prediction_failure_retries_on_normal_poll_without_refitting():
    scheduler = bare_scheduler()
    scheduler._pending_update_round = 1000
    scheduler._trigger_update_chain = Mock(return_value=True)
    scheduler._fetch_latest_round_from_web = Mock(side_effect=AssertionError("retry needs no network"))
    scheduler._notify_prediction_complete = Mock()
    with patch("src.automation.auto_scheduler.datetime") as clock, patch(
        "src.automation.auto_scheduler.subprocess.run",
        side_effect=[Mock(returncode=1, stderr="save failed"), Mock(returncode=0)],
    ) as run:
        clock.now.return_value = datetime(2026, 9, 5, 21, 0)
        assert scheduler._check_new_round_intensive() is False
        assert scheduler._pending_prediction_round == 1000
        scheduler._notify_prediction_complete.assert_not_called()
        scheduler.callbacks["optimization_complete"].assert_not_called()
        assert scheduler._check_new_round() is True
    assert scheduler._pending_prediction_round is None
    scheduler._trigger_update_chain.assert_called_once_with(1000)
    scheduler._notify_prediction_complete.assert_called_once_with()
    scheduler.callbacks["optimization_complete"].assert_called_once_with()
    assert run.call_count == 2


def test_pending_policy_retry_does_not_clear_state_when_saved_data_is_missing():
    scheduler = bare_scheduler()
    scheduler._pending_update_round = 1001
    scheduler.db_manager.get_last_round = lambda: 1000
    scheduler._fetch_latest_round_from_web = Mock(return_value=1001)
    scheduler._fetch_and_save_new_round = Mock(return_value=False)
    scheduler._trigger_update_chain = Mock()
    assert scheduler._check_new_round() is False
    assert scheduler._pending_update_round == 1001
    scheduler._fetch_and_save_new_round.assert_called_once_with(1001)
    scheduler._trigger_update_chain.assert_not_called()
    assert scheduler.job_status["check_new_round"]["fail"] == 1


def test_bulk_generation_uses_shared_factory_and_builds_before_prediction(monkeypatch, tmp_path):
    from src.scripts import bulk_predict_once

    db = SimpleNamespace(get_last_round=lambda: 1000, get_numbers_by_round=lambda r: (r, "", "2099-01-03"))
    tracker = Mock()
    tracker.get_issued_combos.return_value = []
    install_module(monkeypatch, "src.core.db_manager", DatabaseManager=lambda: db)
    install_module(monkeypatch, "src.core.prediction_tracker", PredictionTracker=lambda: tracker)
    events = []
    predictions = [{"numbers": [1, 2, 3, 4, 5, n], "source": "HistoricalFilters"} for n in range(6, 11)]
    predictor = SimpleNamespace(
        build_pool=lambda: events.append("build"),
        predict=Mock(side_effect=lambda **kwargs: events.append("predict") or predictions),
    )
    factory = Mock(return_value=predictor)
    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_predictor", factory)
    monkeypatch.setattr(bulk_predict_once, "ROOT", str(tmp_path))
    bulk_predict_once.main()
    factory.assert_called_once_with(db)
    assert events == ["build", "predict"]
    tracker.save_predictions.assert_called_once_with(1001, predictions, replace=False, require_new=True)
