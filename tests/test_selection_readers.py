"""Reader consistency across a crashed or competing score-policy writer."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


WRITER = r"""
import os,sys,time
from pathlib import Path
from src.core import extremeness_threshold_selector as sel
base,mode,label = Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
sel._project_root=lambda:str(base)
target=base/sel.POLICY_PATH
report=base/'results/extremeness_threshold_curve_20.json'
curve={'latest_round':20,'curve':[{'target_K':label,'lift':label}]}
policy={'round':20,'effective_target_K':label}
replace=os.replace
def interrupted(source,dest):
    if mode=='rollback' and (Path(dest)==target or Path(source).name=='previous.json'):
        raise PermissionError('injected publication and restore failure')
    replace(source,dest)
    if Path(dest)==report:
        if mode=='exit':
            os._exit(79)
        if mode=='pause':
            (base/'ready').touch()
            for _ in range(600):
                if (base/'release').exists(): break
                time.sleep(.05)
os.replace=interrupted
try:
    sel._publish_selection(curve,policy,sel.POLICY_PATH,20)
except OSError:
    if mode=='rollback':sys.exit(78)
    raise
"""


def start_writer(root, mode, label):
    return subprocess.Popen([sys.executable, "-c", WRITER, str(root), mode, str(label)], cwd=Path.cwd())


@pytest.fixture
def score_reader(tmp_path, monkeypatch):
    from src.core import extremeness_threshold_selector as sel
    from src.scripts import enhanced_dashboard_v2 as dashboard

    monkeypatch.setenv("LOTTO_POOL_MODE", "score")
    monkeypatch.setenv("LOTTO_SCORING_METHOD", "hybrid")  # 후보 수 K 를 다시 고르는 예전 점수 방식
    monkeypatch.setattr(sel, "_project_root", lambda: str(tmp_path))
    monkeypatch.setattr(dashboard, "EnhancedLottoDashboard", lambda: SimpleNamespace(project_root=str(tmp_path)))

    def read():
        with dashboard.app.test_request_context("/api/extremeness-pool"):
            return dashboard.get_extremeness_pool().get_json()

    return sel, read


@pytest.mark.parametrize("mode,code", [("exit", 79), ("rollback", 78)])
def test_dead_writer_or_failed_rollback_does_not_mix_reports(tmp_path, score_reader, mode, code):
    sel, read = score_reader
    assert start_writer(tmp_path, "normal", 101).wait(timeout=45) == 0
    previous = (tmp_path / sel.POLICY_PATH).read_bytes()
    assert start_writer(tmp_path, mode, 202).wait(timeout=45) == code
    assert (tmp_path / sel.POLICY_PATH).read_bytes() == previous
    broken = read()
    print(mode, "after fault", broken)
    assert start_writer(tmp_path, "normal", 303).wait(timeout=45) == 0
    assert read()["lift"] == 303
    assert broken["target_K"] == broken["lift"] == 101


def test_two_process_writers_and_reader_use_one_generation(tmp_path, score_reader):
    sel, read = score_reader
    assert start_writer(tmp_path, "normal", 101).wait(timeout=45) == 0
    first = start_writer(tmp_path, "pause", 202)
    second = None
    try:
        deadline = time.monotonic() + 30
        while not (tmp_path / "ready").exists():
            assert first.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        during = read()
        second = start_writer(tmp_path, "normal", 303)
        try:
            second.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        overlap = read()
    finally:
        (tmp_path / "release").touch()
        assert first.wait(timeout=45) == 0
        if second is not None:
            assert second.wait(timeout=45) == 0
    after = read()
    print("during, overlap, after", during, overlap, after)
    for view in (during, overlap, after):
        assert view["target_K"] == view["lift"]
    assert after["target_K"] == 303


def test_the_pool_card_tells_what_is_left_when_the_watch_narrowed_it(tmp_path, score_reader, monkeypatch):
    from src.scripts import enhanced_dashboard_v2 as dashboard

    _, read = score_reader
    assert start_writer(tmp_path, "normal", 101).wait(timeout=45) == 0
    pool = {"round": 21, "kept": 80, "uneven": []}
    monkeypatch.setattr(dashboard, "_read_pool_summary", lambda root: pool)
    assert read()["target_K"] == read()["lift"] == 101
    pool["uneven"] = [[45, 1.28]]
    view = read()
    assert view["target_K"] == 80 and view["round"] == 21 and "lift" not in view  # 좁히기 전의 양을 잰 성적은 뺀다.


def test_unhashed_policy_keeps_k_but_never_uses_unverified_reports(tmp_path, score_reader):
    sel, read = score_reader
    assert sel.save_policy({"round": 20, "effective_target_K": 123})
    assert sel.save_curve({"latest_round": 21, "curve": [{"target_K": 123, "lift": 999}]}, 21)
    assert sel.load_policy()["effective_target_K"] == 123
    assert read()["target_K"] == 123
    assert "lift" not in read()


def test_mismatched_digest_is_rejected_by_all_readers(tmp_path, score_reader):
    sel, read = score_reader
    assert start_writer(tmp_path, "normal", 123).wait(timeout=45) == 0
    path = tmp_path / sel.POLICY_PATH
    data = json.loads(path.read_bytes())
    data["curve_sha256"] = "0" * 64
    path.write_text(json.dumps(data), encoding="utf8")
    assert sel.load_policy() is None
    assert read()["error"] is True
