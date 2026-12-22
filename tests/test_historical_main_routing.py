"""Execute isolated main.py control-flow blocks; never import or run the application."""

import ast
import builtins
import copy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "main.py"


def assigns(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)


def block_with_assignment(tree, name):
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and any(assigns(statement, name) for statement in body):
            return body
    raise AssertionError(f"No block assigns {name}")


def run_statements(statements, environment):
    tree = ast.fix_missing_locations(ast.Module(body=copy.deepcopy(statements), type_ignores=[]))
    exec(compile(tree, "<isolated main.py control flow>", "exec"), environment)


@pytest.fixture
def isolated_main(monkeypatch):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    env = {
        "__builtins__": {**vars(builtins), "open": Mock(side_effect=AssertionError("No application file writes"))},
        "logging": Mock(),
        "os": SimpleNamespace(environ={}),
        "time": SimpleNamespace(time=lambda: 10.0),
        "args": SimpleNamespace(
            predict_only=False,
            fetch_only=False,
            parallel=True,
            dynamic_filter=True,
            skip_validation=False,
            skip_optimization=False,
            full_filter=True,
            force_filter=True,
            stream_processing=True,
            batch_size=50000,
            memory_limit=1500,
            fast_extremeness_only=False,
            skip_ml=False,
            skip_backtest=False,
            realtime_learning=True,
            no_realtime_learning=False,
        ),
        "_causal_pool_mode": True,
        "ML_AVAILABLE": True,
        "DYNAMIC_FILTER_AVAILABLE": True,
        "ensemble_predictor": object(),
        "latest_round": 1239,
        "db_manager": SimpleNamespace(get_latest_round=lambda: 1239, get_last_round=lambda: 1239,
                                      get_numbers_by_round=lambda r: (r, "", "2099-01-03")),
        "log_memory": Mock(),
        "_ml_preds_bundle": {},
    }
    forbidden = Mock(side_effect=AssertionError("Legacy filtering must not execute"))
    for name in (
        "CombinationManager",
        "FilterManager",
        "FilterValidator",
        "AdaptiveFilterOptimizer",
        "EnhancedDynamicFilterManager",
    ):
        env[name] = forbidden
    state = Mock()
    state.check_sync_needed.return_value = True
    state.observe_database_round.return_value = True
    state.update_state.return_value = True
    policy = {"train_until": 1239, "fingerprint": "isolated-policy"}
    ensure = Mock(return_value=policy)
    settings = {"automatic-thresholds": True, "candidate-selection": "calibrated"}
    read_config = Mock(return_value=settings)
    signal_extractor = Mock(return_value=None)
    save_signal = Mock()
    predictor = Mock()
    predictor.target_K = 8145060
    predictor._historical_policy = policy
    predictor.predict.return_value = [
        {"numbers": list(range(start, start + 6)), "source": "HistoricalFilter"} for start in range(1, 31, 6)
    ]
    factory = Mock(return_value=predictor)
    mode = ["historical_filters"]
    modules = {
        "src.core.integrated_filter_manager": {"IntegratedFilterManager": forbidden},
        "src.core.weighted_filter_system": {"WeightedFilterSystem": forbidden},
        "src.core.parallel_filter_manager": {"ParallelFilterManager": forbidden},
        "src.core.system_state_manager": {"SystemStateManager": lambda: state},
        "src.core.historical_filter_policy": {
            "HistoricalFilterPolicy": lambda db: SimpleNamespace(ensure=ensure, _config=read_config)
        },
        "src.core.pool_prediction_factory": {"get_pool_mode": lambda: mode[0], "get_pool_predictor": factory},
        "src.core.extremeness_pool_predictor": {
            "ExtremenessPoolPredictor": SimpleNamespace(_ml_number_signal=signal_extractor)
        },
        "src.core.weekly_signal": {"save_weekly_signal": save_signal},
        "src.core.prediction_tracker": {"PredictionTracker": lambda: SimpleNamespace(get_issued_combos=lambda rnd: [])},
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(__import__("sys").modules, name, module)
    env["generate_final_predictions"] = Mock(side_effect=AssertionError("Historical failures must not use fallback"))
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_uses_causal_pool")
    run_statements([helper], env)
    return SimpleNamespace(
        tree=tree,
        env=env,
        state=state,
        ensure=ensure,
        predictor=predictor,
        factory=factory,
        mode=mode,
        forbidden=forbidden,
        policy=policy,
        settings=settings,
        read_config=read_config,
        signal_extractor=signal_extractor,
        save_signal=save_signal,
    )


def startup_block(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(assigns(item, "state_mgr") for item in node.body):
            return node
    raise AssertionError("Startup synchronization block not found")


def final_prediction_block(tree):
    body = block_with_assignment(tree, "_use_extreme_pool")
    start = next(i for i, item in enumerate(body) if assigns(item, "_use_extreme_pool")) - 1
    end = next(i for i in range(start, len(body)) if assigns(body[i], "predictions_to_save"))
    assert assigns(body[start], "final_predictions")
    return body[start:end]


def test_historical_default_skips_all_legacy_filter_stages_even_when_their_flags_are_enabled(isolated_main):
    context = isolated_main
    body = block_with_assignment(context.tree, "_historical_mode")
    start = next(i for i, node in enumerate(body) if assigns(node, "_historical_mode")) - 1
    end = next(
        i
        for i in range(start, len(body))
        if isinstance(body[i], ast.If) and ast.unparse(body[i].test) == "not args.skip_ml and (not _causal_pool_mode)"
    )
    run_statements(body[start:end], context.env)
    context.forbidden.assert_not_called()
    assert context.env["_skip_legacy_filters"] is True
    assert context.env["_fast_extreme"] is True
    assert context.env["filter_manager"] is None
    assert context.env["enhanced_filter_manager"] is None
    assert "parallel_filter_manager" not in context.env


@pytest.mark.parametrize(
    "mode,enabled,predict_only,skip",
    [
        ("historical_filters", "1", False, True),
        ("historical_filters", "0", False, False),
        ("score", "1", False, False),
        ("score", "1", True, True),
    ],
)
def test_pool_kill_switch_and_explicit_score_mode_preserve_legacy_routing(
    isolated_main, mode, enabled, predict_only, skip
):
    context = isolated_main
    context.mode[0] = mode
    context.env["os"].environ["LOTTO_USE_EXTREMENESS_POOL"] = enabled
    context.env["args"].predict_only = predict_only
    body = block_with_assignment(context.tree, "_historical_mode")
    start = next(i for i, node in enumerate(body) if assigns(node, "_historical_mode")) - 1
    end = next(i for i in range(start, len(body)) if assigns(body[i], "_skip_legacy_filters")) + 1
    run_statements(body[start:end], context.env)
    assert context.env["_skip_legacy_filters"] is skip


@pytest.mark.parametrize("fast,generated", [("1", False), ("0", True)])
def test_unused_base_combinations_are_not_generated_in_fast_mode(isolated_main, fast, generated):
    env = isolated_main.env
    isolated_main.mode[0] = "score"
    env["os"].environ["LOTTO_FAST_EXTREMENESS_ONLY"] = fast
    env["db_manager"].combinations_db = SimpleNamespace(check_base_combinations_exist=lambda: False)
    manager = Mock()
    env["CombinationManager"] = Mock(return_value=manager)
    env["args"].dynamic_filter = False
    body = block_with_assignment(isolated_main.tree, "_historical_mode")
    start = next(i for i, node in enumerate(body) if assigns(node, "_historical_mode")) - 1
    end = next(
        i + 1
        for i in range(start, len(body))
        if isinstance(body[i], ast.If) and "check_base_combinations_exist" in ast.unparse(body[i])
    )
    run_statements(body[start:end], env)
    assert manager.generate_base_combinations.called is generated


def test_fetch_only_startup_records_data_without_claiming_work(isolated_main):
    context = isolated_main
    context.env["args"].fetch_only = True
    run_statements([startup_block(context.tree)], context.env)
    context.state.observe_database_round.assert_called_once_with(1239)
    context.ensure.assert_not_called()
    context.state.update_state.assert_not_called()


def test_startup_respects_disabled_pool(isolated_main):
    context = isolated_main
    context.env["os"].environ["LOTTO_USE_EXTREMENESS_POOL"] = "0"
    run_statements([startup_block(context.tree)], context.env)
    context.ensure.assert_not_called()
    context.state.update_state.assert_not_called()


def test_startup_defers_policy_until_data_collection_is_complete(isolated_main):
    context = isolated_main
    run_statements([startup_block(context.tree)], context.env)
    context.ensure.assert_not_called()
    context.state.update_state.assert_not_called()
    run_statements(final_prediction_block(context.tree), context.env)
    context.ensure.assert_called_once_with()
    context.factory.assert_called_once_with(context.env["db_manager"])
    context.predictor.build_pool.assert_called_once_with()
    context.predictor.predict.assert_called_once_with(num_sets=5, ml_predictions=None, prior_tickets=[])
    assert context.env["final_predictions"] == context.predictor.predict.return_value
    context.env["generate_final_predictions"].assert_not_called()


@pytest.mark.parametrize("failure", ["policy", "pool", "prediction", "empty", "short"])
@pytest.mark.parametrize("mode", ["historical_filters", "score"])
def test_final_failures_never_publish_numbers_from_another_method(isolated_main, mode, failure):
    context = isolated_main
    context.mode[0] = mode
    if mode == "score":
        if failure == "policy":
            pytest.skip("점수 방식은 이력 필터 정책을 쓰지 않는다")
        context.env["os"].environ["LOTTO_REFRESH_K_ON_PREDICT"] = "0"
    if failure == "policy":
        context.ensure.side_effect = RuntimeError("policy failed")
    elif failure == "pool":
        context.predictor.build_pool.side_effect = RuntimeError("pool failed")
    elif failure == "prediction":
        context.predictor.predict.side_effect = RuntimeError("prediction failed")
    elif failure == "short":
        context.predictor.predict.return_value = context.predictor.predict.return_value[:4]
    else:
        context.predictor.predict.return_value = []
    with pytest.raises(RuntimeError):
        run_statements(final_prediction_block(context.tree), context.env)
    context.env["generate_final_predictions"].assert_not_called()


def test_final_prediction_cannot_publish_completion_against_a_newer_database(isolated_main):
    context = isolated_main
    context.predictor._historical_policy = {"train_until": 1238}
    with pytest.raises(RuntimeError):
        run_statements(final_prediction_block(context.tree), context.env)
    context.state.update_state.assert_not_called()
    context.env["generate_final_predictions"].assert_not_called()


def test_final_stage_marker_write_failure_is_not_silently_accepted(isolated_main):
    context = isolated_main
    context.state.update_state.return_value = False
    with pytest.raises(RuntimeError):
        run_statements(final_prediction_block(context.tree), context.env)
    context.state.update_state.assert_called_once_with(1239, components=["pattern", "filter"])
    context.env["generate_final_predictions"].assert_not_called()


@pytest.mark.parametrize("changed", [True, False])
def test_main_does_not_report_success_for_changed_round_or_storage_failure(isolated_main, changed):
    context = isolated_main
    body = block_with_assignment(context.tree, "_use_extreme_pool")
    start = next(
        i for i, node in enumerate(body)
        if isinstance(node, ast.ImportFrom) and node.module == "src.core.prediction_guard"
        and any(alias.name == "verify_prediction_round" for alias in node.names)
    )
    end = next(i for i, node in enumerate(body[start:], start)
               if isinstance(node, ast.If) and "save_predictions" in ast.unparse(node.test))
    tracker = Mock()
    tracker.save_predictions.return_value = False
    context.env.update(prediction_tracker=tracker, predictions_to_save=[{"numbers": [1, 2, 3, 4, 5, 6]}],
                       _prediction_cutoff=1238 if changed else 1239)
    with pytest.raises(RuntimeError):
        run_statements(body[start:end + 1], context.env)
    assert tracker.save_predictions.call_count == int(not changed)
    if not changed:
        tracker.save_predictions.assert_called_once_with(1240, context.env["predictions_to_save"], require_new=True)


def test_outer_main_error_handler_reraises_instead_of_reporting_success(isolated_main):
    function = next(
        node for node in isolated_main.tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    outer = next(node for node in function.body if isinstance(node, ast.Try) and node.finalbody)
    assert any(isinstance(item, ast.Raise) for handler in outer.handlers for item in handler.body)


def test_causal_route_is_resolved_before_data_collection_and_policy_fitting(isolated_main):
    context = isolated_main
    function = next(node for node in context.tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    route = next(node for node in function.body if assigns(node, "_causal_pool_mode"))
    assert ast.unparse(route.value) == "_uses_causal_pool(args)"
    assert route.lineno < startup_block(context.tree).lineno
    assert context.env["_uses_causal_pool"](context.env["args"]) is True
    context.read_config.assert_called_once_with()
    context.ensure.assert_not_called()


@pytest.mark.parametrize("automatic,selection", [(True, "calibrated"), (True, "legacy"), (False, "calibrated")])
def test_skip_ml_conflict_is_rejected_before_any_training(isolated_main, automatic, selection):
    context = isolated_main
    context.settings.update({"automatic-thresholds": automatic, "candidate-selection": selection})
    context.env["args"].skip_ml = True
    with pytest.raises(ValueError, match="--skip-ml.*automatic-thresholds"):
        context.env["_uses_causal_pool"](context.env["args"])
    context.ensure.assert_not_called()
    context.factory.assert_not_called()


@pytest.mark.parametrize("reason", ["fetch_only", "disabled_pool", "score", "legacy_selection"])
def test_noncausal_routes_preserve_skip_ml_and_fetch_only(isolated_main, reason):
    context = isolated_main
    context.env["args"].skip_ml = True
    if reason == "fetch_only":
        context.env["args"].fetch_only = True
    elif reason == "disabled_pool":
        context.env["os"].environ["LOTTO_USE_EXTREMENESS_POOL"] = "0"
    elif reason == "score":
        context.mode[0] = "score"
    else:
        context.settings.update({"automatic-thresholds": False, "candidate-selection": "legacy"})
    assert context.env["_uses_causal_pool"](context.env["args"]) is False
    if reason != "legacy_selection":
        context.read_config.assert_not_called()
    context.ensure.assert_not_called()


def test_causal_route_configuration_failure_cannot_silently_enable_legacy_ml(isolated_main):
    context = isolated_main
    context.read_config.side_effect = ValueError("Invalid selection configuration")
    with pytest.raises(ValueError, match="Invalid selection"):
        context.env["_uses_causal_pool"](context.env["args"])


@pytest.mark.parametrize("stage", ["skip_ml", "skip_backtest", "realtime_learning"])
def test_causal_mode_does_not_execute_legacy_models_or_their_evaluation(isolated_main, stage):
    context = isolated_main
    condition = next(
        node for node in ast.walk(context.tree)
        if isinstance(node, ast.If)
        and "_causal_pool_mode" in ast.unparse(node.test)
        and f"args.{stage}" in ast.unparse(node.test)
        and any(isinstance(child, ast.Try) for child in ast.walk(node))
    )
    context.env.update({
        "LSTMPredictor": context.forbidden,
        "EnsemblePredictor": context.forbidden,
        "BayesianFilter": context.forbidden,
        "RealtimeLearningSystem": context.forbidden,
    })
    run_statements([condition], context.env)
    context.forbidden.assert_not_called()
    context.ensure.assert_not_called()


def test_causal_prediction_does_not_inject_or_save_unproven_external_signal(isolated_main):
    context = isolated_main
    context.env["_ml_preds_bundle"] = {"lstm": [{"numbers": [1, 2, 3, 4, 5, 6], "confidence": 0.99}]}
    run_statements(final_prediction_block(context.tree), context.env)
    context.predictor.predict.assert_called_once_with(num_sets=5, ml_predictions=None, prior_tickets=[])
    context.signal_extractor.assert_not_called()
    context.save_signal.assert_not_called()


def test_explicit_legacy_selection_keeps_existing_ml_signal_input(isolated_main):
    context = isolated_main
    context.env["_causal_pool_mode"] = False
    bundle = {"ensemble": [{"numbers": [1, 2, 3, 4, 5, 6]}]}
    context.env["_ml_preds_bundle"] = bundle
    run_statements(final_prediction_block(context.tree), context.env)
    context.predictor.predict.assert_called_once_with(num_sets=5, ml_predictions=bundle, prior_tickets=[])
    context.signal_extractor.assert_called_once_with(bundle)
    context.save_signal.assert_not_called()


@pytest.mark.parametrize("save_fails", [False, True])
def test_weekly_signal_is_saved_for_the_next_round_and_failure_is_visible(isolated_main, save_fails):
    context = isolated_main
    context.env["_causal_pool_mode"] = False
    signal = context.signal_extractor.return_value = [0.5] * 45
    context.save_signal.side_effect = OSError("disk full") if save_fails else None
    run_statements(final_prediction_block(context.tree), context.env)
    context.save_signal.assert_called_once_with(1240, signal)
    assert len(context.env["final_predictions"]) == 5
    assert context.env["logging"].warning.called is save_fails


@pytest.mark.parametrize("confidence", [None, 0.7])
def test_final_prediction_display_and_payload_preserve_unknown_confidence(isolated_main, confidence):
    context = isolated_main
    display = next(
        node for node in ast.walk(context.tree)
        if isinstance(node, ast.For) and ast.unparse(node.target) == "(i, prediction)"
        and ast.unparse(node.iter) == "enumerate(final_predictions, 1)"
    )
    context.env.update({
        "final_predictions": [{"numbers": [1, 2, 3, 4, 5, 6], "confidence": confidence,
                               "source": "HistoricalFilter-Calibrated"}],
        "predictions_to_save": [],
        "analyze_number_characteristics": lambda ticket: {},
    })
    run_statements([display], context.env)
    assert context.env["predictions_to_save"][0]["confidence"] == confidence
    displayed = "\n".join(str(call.args[0]) for call in context.env["logging"].info.call_args_list)
    assert ("미제공" in displayed) is (confidence is None)
    if confidence is None:
        assert "0.0%" not in displayed


@pytest.mark.parametrize("has_signal,state_saved", [(True, True), (False, True), (True, False)])
def test_score_mode_records_only_the_work_that_finished(isolated_main, has_signal, state_saved):
    context = isolated_main
    context.mode[0] = "score"
    context.env["_causal_pool_mode"] = False
    context.env["os"].environ["LOTTO_REFRESH_K_ON_PREDICT"] = "0"
    context.signal_extractor.return_value = [1.0] * 45 if has_signal else None
    context.state.update_state.return_value = state_saved
    run_statements(final_prediction_block(context.tree), context.env)
    expected = ["pattern", "filter"] + (["ml"] if has_signal else [])
    context.state.update_state.assert_called_once_with(1239, components=expected)
    assert len(context.env["final_predictions"]) == 5
    assert context.env["logging"].warning.called is (not state_saved)


def backtest_stage(tree):
    return next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.If) and "args.skip_backtest" in ast.unparse(node.test)
        and "_fast_extreme" in ast.unparse(node.test) and "report_pool_backtest" in ast.unparse(node)
    )


@pytest.mark.parametrize("skip", [False, True])
def test_fast_mode_checks_only_the_method_that_makes_the_five_tickets(isolated_main, skip):
    context = isolated_main
    context.env["args"].skip_backtest = skip
    report = Mock()
    context.env.update(_causal_pool_mode=False, _fast_extreme=True, report_pool_backtest=report,
                       auto_adjustment=None, OptimizedBacktestingFramework=context.forbidden)
    run_statements([backtest_stage(context.tree)], context.env)
    context.forbidden.assert_not_called()
    assert report.call_count == int(not skip)


@pytest.mark.parametrize("mode,result", [("historical_filters", None), ("score", None), ("score", "ok"),
                                         ("score", RuntimeError("fold failed"))])
def test_pool_backtest_report_never_keeps_an_old_or_partial_result(isolated_main, monkeypatch, mode, result):
    context = isolated_main
    context.mode[0] = mode
    summary = {"rank_hit_rate": 0.1, "rand_pool_hit": 0.1, "rand_all_hit": 0.12, "mean_bm": 1.8, "rand_pool_bm": 1.8,
               "rand_all_bm": 1.8, "lift_rounds_vs_all": -3, "lift_rounds_vs_pool": 0, "n": 150, "folds": 5,
               "weighted_folds": 0}
    run = Mock(side_effect=result if isinstance(result, Exception) else None,
               return_value=summary if result == "ok" else None)
    module = ModuleType("src.scripts.backtest_extremeness_prediction")
    module.run_pool_selection_backtest = run
    monkeypatch.setitem(__import__("sys").modules, module.__name__, module)
    helper = next(node for node in context.tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "report_pool_backtest")
    run_statements([helper], context.env)
    context.env["_POOL_BACKTEST_SUMMARY"] = {"old": True}
    context.env["report_pool_backtest"](context.env["db_manager"])
    assert context.env.get("_POOL_BACKTEST_SUMMARY") == (summary if result == "ok" else None)
    assert run.called is (mode == "score")
    text = "\n".join(str(call.args[0]) for call in context.env["logging"].info.call_args_list)
    if result == "ok":
        assert "-3회" in text and "0/5" in text and "우위" not in text and "더 적중" not in text
