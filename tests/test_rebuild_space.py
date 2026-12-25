"""자동 시험을 통과한 코드만 화면 서버에 나가는지."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github/scripts/rebuild_space.py"


@pytest.fixture
def rebuild(monkeypatch):
    """확인 프로그램. 화면을 다시 지으면 built 에 남는다."""
    spec = importlib.util.spec_from_file_location("rebuild_space", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.built = []
    space = SimpleNamespace(restart_space=lambda name, factory_reboot: module.built.append((name, factory_reboot)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda token: space))
    monkeypatch.setenv("HF_TOKEN", "열쇠")
    monkeypatch.delenv("FORCE", raising=False)
    return module


def commit(sha, message="fix: 고침", author="사람"):
    return {"sha": sha, "commit": {"message": message, "author": {"name": author}}}


def issued(sha):
    return commit(sha, "bulk: 예측 누적 [skip ci]", "github-actions[bot]")


def run(sha, conclusion="success", status="completed", event="push"):
    return {"head_sha": sha, "conclusion": conclusion, "status": status, "event": event}


def github(commits, runs):
    def get(path):
        if path.startswith("commits"):
            page = int(path.split("&page=")[1])
            return commits[100 * (page - 1):100 * page]
        return {"workflow_runs": runs}
    return get


@pytest.mark.parametrize("commits, runs, passed, reason", [
    ([issued("d2"), issued("d1"), commit("new"), commit("old")], [run("new"), run("old", "failure")], True, "통과했습니다"),
    ([issued("d1"), commit("new"), commit("old")], [run("new", "failure"), run("old")], False, "failure"),  # 앞 커밋의 통과는 소용없다.
    ([commit("new"), commit("old")], [run("new", None, "in_progress"), run("old")], False, "아직 끝나지 않았습니다"),
    ([commit("new")], [run("new", "cancelled")], False, "cancelled"),
    ([commit("new")], [], False, "돈 기록 없음"),
    ([commit("new")], [run("new", event="pull_request")], False, "돈 기록 없음"),
    ([issued("d1"), commit("new")], [run("d1", event="workflow_dispatch"), run("new", "failure")], True, "통과했습니다"),  # 같은 코드를 손으로 다시 돌렸다.
    ([commit("sneaky", "fix: [skip ci] 를 적은 코드 커밋"), commit("old")], [run("old")], False, "돈 기록 없음"),
    ([issued(f"d{i}") for i in range(250)] + [commit("new")], [run("new")], True, "통과했습니다"),
])
def test_only_the_newest_code_counts(rebuild, commits, runs, passed, reason):
    assert rebuild.verdict(github(commits, runs))[0] is passed and reason in rebuild.verdict(github(commits, runs))[1]


def test_the_page_is_rebuilt_only_after_the_tests_pass(rebuild, monkeypatch, capsys):
    again = [("jungman-yoon/lotto-dashboard", True)]
    monkeypatch.setattr(rebuild, "verdict", lambda: (False, "통과하지 못했습니다"))
    assert rebuild.main() == 0 and rebuild.built == [] and "::warning::" in capsys.readouterr().out
    monkeypatch.setenv("FORCE", "true")  # 급할 때 손으로 켠다.
    assert rebuild.main() == 0 and rebuild.built == again
    monkeypatch.setenv("FORCE", "false")
    monkeypatch.setattr(rebuild, "verdict", lambda: (True, "통과했습니다"))
    assert rebuild.main() == 0 and rebuild.built == again * 2
    monkeypatch.delenv("HF_TOKEN")
    assert rebuild.main() == 0 and rebuild.built == again * 2


def test_not_knowing_is_not_passing(rebuild, monkeypatch):
    """GitHub 에 물어보지 못하면 다시 짓지 않고 실패로 끝난다."""
    def broken():
        raise OSError("연결 실패")

    monkeypatch.setattr(rebuild, "verdict", broken)
    with pytest.raises(OSError):
        rebuild.main()
    with pytest.raises(RuntimeError, match="코드 커밋"):
        rebuild.newest_code(github([issued("d1")], []))
    assert rebuild.built == []


def test_every_way_to_the_page_goes_through_the_check():
    ways = []
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        assert "restart_space" not in text, f"{path.name} 이 확인 없이 화면을 다시 짓습니다"
        if "secrets.HF_TOKEN" not in text:
            continue
        ways.append(path.stem)
        flow = yaml.safe_load(text)
        assert flow["permissions"]["actions"] == "read" and "rebuild_space.py" in text and "GH_TOKEN: ${{ github.token }}" in text
    assert ways == ["hf-sync", "latest-result", "weekly-predict"]
    sync = yaml.safe_load((ROOT / ".github/workflows/hf-sync.yml").read_text(encoding="utf-8"))
    start = sync[True]  # YAML 은 on 을 참으로 읽는다.
    assert "push" not in start and start["workflow_run"] == {"workflows": ["Tests"], "types": ["completed"], "branches": ["main"]}
    assert yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))["name"] == "Tests"
