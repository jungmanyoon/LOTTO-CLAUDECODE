"""Run only the weekly staging commands in new, local Git indexes."""
import os
from pathlib import Path
import shutil
import subprocess
import textwrap

import pytest


@pytest.mark.parametrize("signal", ["present", "untracked_absent", "tracked_absent", "required_absent"])
def test_weekly_staging_preserves_required_results(tmp_path, signal):
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/weekly-predict.yml").read_text("utf8")
    script = textwrap.dedent(workflow[workflow.index("          git add -f data/lotto_numbers.db"):
                                     workflow.index("          if git diff --cached --quiet")])
    # Only execute staging. Never run any commit, network command or other workflow step.
    allowed = {"git add -f data/lotto_numbers.db data/predictions/ data/ml_signal.json \\",
               "configs/extremeness_pool_policy.json configs/extremeness_weights.json 2>/dev/null || true",
               "git add -f data/lotto_numbers.db data/predictions/",
               "for path in data/ml_signal.json configs/extremeness_pool_policy.json configs/extremeness_weights.json "
               "configs/popularity_model.json data/stage_rules.json data/rare_patterns.json; do",
               'if [ -f "$path" ]; then git add -f -- "$path"; fi', "done"}
    assert all(line.strip() in allowed for line in script.splitlines())
    git = shutil.which("git")
    assert git
    if os.name == "nt":
        # git 은 Git/cmd 또는 Git/mingw64/bin 에서 잡힌다. System32의 bash(WSL)를 쓰지 않도록 Git 폴더에서 찾는다.
        candidates = [parent / "bin/bash.exe" for parent in Path(git).resolve().parents]
        bash = str(next(path for path in candidates if path.is_file()))
    else:
        bash = shutil.which("bash")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "BASH_ENV"))}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)

    def command(*args):
        return subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, env=env, check=True).stdout.strip()

    command(git, "init", "-q")
    db = "data/lotto_numbers.db"
    predictions = "data/predictions/predictions.db"
    ml = "data/ml_signal.json"
    paths = [predictions, "configs/extremeness_pool_policy.json", "configs/extremeness_weights.json",
             "configs/popularity_model.json", "data/stage_rules.json", "data/rare_patterns.json"]
    if signal != "required_absent":
        paths.append(db)
    if signal in ("present", "required_absent"):
        paths.append(ml)
    for name in paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test result", encoding="utf8")
    if signal == "tracked_absent":
        blob = command(git, "hash-object", "-w", predictions)
        command(git, "update-index", "--add", "--cacheinfo", "100644", blob, ml)
    result = subprocess.run([bash, "--noprofile", "--norc", "-e", "-c", script], cwd=tmp_path, env=env,
                            capture_output=True, text=True)
    if signal == "required_absent":
        assert result.returncode != 0
        return
    assert result.returncode == 0, result.stderr
    staged = set(command(git, "ls-files").splitlines())
    assert {db, predictions} <= staged
    assert set(paths) <= staged
    assert (ml in staged) == (signal != "untracked_absent")


def test_weekly_job_never_publishes_failed_runs():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/weekly-predict.yml").read_text("utf8")
    tail = workflow.split("python main.py --once", 1)[1]
    assert "if: always()" not in tail
    assert "git pull --rebase --autostash 2>/dev/null || true" not in tail
