"""화면 서버(Hugging Face)를 최신 main 으로 다시 짓는다. 가장 새 코드 커밋이 자동 시험(Tests)을 통과했을 때만 한다.

화면 서버는 지을 때마다 main 을 새로 받는다. 그래서 다시 짓는 길(시험이 끝났을 때, 6시간마다, 당첨번호 반영, 주간 작업)은
모두 이 파일을 거친다. 하나라도 따로 지으면 시험에서 걸린 코드가 그 길로 화면에 나간다.
매시 발행과 주간 결과 커밋은 자동 시험이 돌지 않으므로 건너뛰고, 그 앞의 코드 커밋을 본다.
"""
import json
import os
import sys
import urllib.request

SPACE = "jungman-yoon/lotto-dashboard"


def api(path):
    url = f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{os.environ['GITHUB_REPOSITORY']}/{path}"
    headers = {"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": "application/vnd.github+json"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as reply:
        return json.load(reply)


def newest_code(get):
    """가장 새 코드 커밋과, 그 뒤에 쌓인 발행 커밋들."""
    later = []
    for page in range(1, 31):  # 매시 발행만 3,000번(넉 달) 쌓일 때까지 찾는다.
        commits = get(f"commits?sha=main&per_page=100&page={page}")
        for commit in commits:
            detail = commit["commit"]
            if detail["author"]["name"] != "github-actions[bot]" or "[skip ci]" not in detail["message"]:
                return commit["sha"], later
            later.append(commit["sha"])
        if len(commits) < 100:
            break
    raise RuntimeError("코드 커밋을 찾지 못했습니다")


def verdict(get=api):
    """(시험을 통과했는지, 까닭). 발행 커밋에서 손으로 돌린 시험도 같은 코드를 본 것이라 함께 친다."""
    code, later = newest_code(get)
    runs = [run for run in get("actions/workflows/tests.yml/runs?branch=main&per_page=100")["workflow_runs"]
            if run["head_sha"] in {code, *later} and run["event"] != "pull_request"]
    if any(run["conclusion"] == "success" for run in runs):
        return True, f"{code[:8]} 이 자동 시험을 통과했습니다"
    if any(run["status"] != "completed" for run in runs):
        return False, f"{code[:8]} 의 자동 시험이 아직 끝나지 않았습니다. 통과하면 그때 다시 짓습니다"
    return False, f"{code[:8]} 이 자동 시험을 통과하지 못했습니다({runs[0]['conclusion'] if runs else '돈 기록 없음'})"


def main():
    if not os.environ.get("HF_TOKEN"):
        print("::warning::HF_TOKEN 이 없어 화면을 다시 짓지 않습니다")
        return 0
    passed, reason = verdict()
    if not passed and os.environ.get("FORCE") != "true":
        print(f"::warning::화면은 앞의 코드 그대로 둡니다. {reason}")
        return 0
    from huggingface_hub import HfApi

    # factory_reboot 이라야 main 을 새로 받는다. 그냥 다시 켜면 옛 코드를 쓴다.
    HfApi(token=os.environ["HF_TOKEN"]).restart_space(SPACE, factory_reboot=True)
    print(f"[OK] 화면을 다시 짓습니다(약 4분). {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
