"""Real selector publication, including the two scheduler callers and main's score branch."""
import ast
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def scored(tmp_path, monkeypatch):
    from src.core import extremeness_threshold_selector as sel
    from src.automation.auto_scheduler import AutoScheduler

    monkeypatch.setenv("LOTTO_POOL_MODE", "score")
    monkeypatch.setenv("LOTTO_SCORING_METHOD", "hybrid")  # 후보 수 K 를 다시 고르는 예전 점수 방식
    monkeypatch.setattr(sel, "_project_root", lambda: str(tmp_path))
    db = SimpleNamespace(get_latest_round=lambda: 20, get_last_round=lambda: 20)
    old = {"round": 19, "effective_target_K": 12345}
    assert sel.save_policy(old)
    curve = {"latest_round": 20, "curve": [{"target_K": 67890, "lift": 1}]}
    policy = dict(
        round=20, effective_target_K=67890, holdout_n=5, evidence="weak", hysteresis="none", selected_metrics={}
    )
    monkeypatch.setattr(sel, "evaluate_threshold_curve", Mock(return_value=curve))
    monkeypatch.setattr(sel, "select_target_k", Mock(return_value=policy))
    scheduler = AutoScheduler.__new__(AutoScheduler)
    scheduler.db_manager = db
    scheduler._pending_update_round = 20
    scheduler.job_status = {"weekly_optimization": {"success": 0, "fail": 0}}
    scheduler.callbacks = {"optimization_complete": Mock(), "refilter_required": Mock()}
    for name in (
        "_cleanup_old_cache",
        "_optimize_databases",
        "_update_filter_criteria",
        "_retrain_models",
        "_trigger_pattern_reanalysis",
        "_trigger_filter_update",
        "_invalidate_ml_cache",
        "_update_system_state",
    ):
        setattr(scheduler, name, Mock())
    return SimpleNamespace(
        sel=sel,
        db=db,
        scheduler=scheduler,
        old=old,
        curve=curve,
        policy=policy,
        path=tmp_path / sel.POLICY_PATH,
        report=tmp_path / sel.CURVE_DIR / "extremeness_threshold_curve_20.json",
    )


@pytest.mark.parametrize("fail", ["policy", "curve"])
@pytest.mark.parametrize("prior", [True, False])
def test_staged_publication_error_preserves_files_and_retries(scored, monkeypatch, fail, prior):
    s = scored
    original = s.path.read_bytes()
    if prior:
        s.report.parent.mkdir(parents=True, exist_ok=True)
        s.report.write_bytes(b'{"previous":true}')
    saved_replace = os.replace
    blocked = s.path if fail == "policy" else s.report

    def fail_publication(source, dest):
        if Path(dest) == blocked:
            raise PermissionError("file busy")
        return saved_replace(source, dest)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", fail_publication)
        with pytest.raises(OSError):
            s.sel.refresh_policy(s.db)
    assert s.path.read_bytes() == original
    assert s.report.read_bytes() == b'{"previous":true}' if prior else not s.report.exists()
    assert s.sel.refresh_policy(s.db)["round"] == 20
    assert json.loads(s.report.read_text()) == s.curve
    assert s.sel.load_policy()["round"] == 20


@pytest.mark.parametrize("caller", ["weekly", "chain", "main"])
@pytest.mark.parametrize("failure", ["policy", "curve", "compute"])
def test_selector_callers_retry_real_publication(scored, monkeypatch, caller, failure):
    s = scored
    scheduler = s.scheduler
    if caller == "main":
        tree = ast.parse(Path("main.py").read_text(encoding="utf-8-sig"))
        branch = next(
            n for n in ast.walk(tree) if isinstance(n, ast.If) and "LOTTO_REFRESH_K_ON_PREDICT" in ast.unparse(n.test)
        )
        invoke = compile(ast.Module(body=[branch], type_ignores=[]), "<main score branch>", "exec")

    def call(ok):
        if caller == "chain":
            assert scheduler._trigger_update_chain(20) is ok
            assert scheduler._pending_update_round == (None if ok else 20)
            assert scheduler._update_system_state.call_count == int(ok)
        elif caller == "weekly":
            scheduler._run_weekly_optimization()
            assert scheduler.job_status["weekly_optimization"]["fail"] == 1
            assert scheduler.job_status["weekly_optimization"]["success"] == int(ok)
            assert scheduler.callbacks["optimization_complete"].call_count == int(ok)
        else:
            exec(invoke, {"os": os, "logging": logging, "db_manager": s.db})

    with monkeypatch.context() as m:
        if failure == "compute":
            m.setattr(s.sel, "evaluate_threshold_curve", Mock(side_effect=ValueError("bad curve")))
        else:
            m.setattr(s.sel, "save_" + failure, Mock(return_value=False if failure == "policy" else None))
        call(False)
    assert s.sel.load_policy() == s.old
    assert not s.report.exists()
    call(True)
    assert s.sel.load_policy()["round"] == 20
    assert json.loads(s.report.read_text()) == s.curve
