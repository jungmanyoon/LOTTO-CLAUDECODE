"""추첨 방송에서 추첨기 구멍 앞에 온 공의 색을 세어 data/broadcast_colors.json 에 쌓는다. 이 PC 에서 한 주에 한 번 돌린다.

공 하나는 한 회차에 많아야 한 번 뽑히지만, 구멍 앞에는 한 회차에 공이 700번 넘게 지나간다. 그래서 어떤 색이 덜 떠오르거나 더 떠오르는
흠이 생기면 번호 기록보다 훨씬 빨리 보인다. 판정은 src/core/broadcast_watch.py 가 한다(docs/BROADCAST_WATCH.md).

    python src/scripts/watch_broadcast.py                 아직 세지 않은 회차를 공식 채널에서 받아 센다
    python src/scripts/watch_broadcast.py 1256 영상.mp4    저장해 둔 영상으로 센다

영상은 회차마다 한 번만 받아 본다. 유튜브가 막으면 돌아가지 않고 멈춘다. 그때는 방송을 직접 저장해 data/broadcast/<회차>.mp4 로 두면 된다.
opencv-python, yt-dlp, ffmpeg 가 있어야 한다. 서버에는 없어도 된다(서버는 쌓인 파일만 읽는다).
"""

import argparse
import logging
import os
from itertools import permutations
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core import broadcast_watch  # noqa: E402

STREAMS = "https://www.youtube.com/channel/UCEk3VwaA6e4H9TW1vSXOjDA/streams"  # 동행복권 공식 채널의 지난 방송
SAVED = ROOT / "data" / "broadcast"  # 사람이 직접 저장한 영상을 두는 곳
EYE = ROOT / "data" / "ball_eye.onnx"  # 화면에서 공의 자리와 색을 찾는 작은 신경망(매개변수 20만 개)
TAIL = 85  # 영상 끝의 이만큼(초)에 추첨이 모두 들어 있다.
MOST = 3  # 한 번에 받는 영상 수의 끝. PC 가 몇 주 꺼져 있었을 때를 위한 것이다.
WIDE, DEEP = 220, 84  # 구멍 아래 칸. 공 지름이 40화소가 되게 맞춘다.
NEAR = 74  # 구멍에서 이만큼(공 1.85개) 안쪽에 온 공만 센다.
# 구멍에 걸린 공의 색(파랑, 초록, 빨강 화소값). 노랑, 파랑, 빨강, 검정, 초록 공 차례다. 77회분 방송의 공 539개로 쟀다.
_PAINT = np.array([[43, 159, 172], [105, 103, 73], [54, 88, 175], [61, 100, 105], [66, 134, 112]], np.float32)


# ---------------------------------------------------------------- 영상 구하기
def _youtube(*options, timeout=300):
    run = subprocess.run(["yt-dlp", "--no-update", "--no-cache-dir", *options], capture_output=True, timeout=timeout)
    if run.returncode:
        raise RuntimeError(run.stderr.decode("utf-8", "replace").strip()[-300:])
    return run.stdout.decode("utf-8", "replace")


def recent_broadcasts():
    """공식 채널의 최근 로또 방송 [(영상 번호, 길이(초), 제목)]"""
    shown = "%(id)s\t%(duration)s\t%(title)s"
    listed = _youtube("--flat-playlist", "--playlist-end", str(4 * MOST), "--print", shown, STREAMS)
    rows = [line.split("\t", 2) for line in listed.splitlines() if line.count("\t") >= 2]
    return [(key, float(length), title) for key, length, title in rows
            if length.replace(".", "").isdigit() and not re.search("연금|Pension", title)]


def find_broadcast(broadcasts, round_number, draw_date):
    """그 회차의 방송. 제목의 회차가 틀린 적이 있어(1252회를 1142회로 적음) 날짜가 맞는 것을 먼저 고른다."""
    year, month, day = draw_date.year, draw_date.month, draw_date.day
    dates = [text for d in (day, f"{day:02}") for text in (f"{draw_date:%B} {d}, {year}", f"{year}년 {month}월 {d}일",
                                                           f"{year}년 {month:02}월 {d}일")]
    for wanted in (dates, [str(round_number)]):
        for broadcast in broadcasts:
            if any(text in broadcast[2] for text in wanted):
                return broadcast
    raise RuntimeError(f"공식 채널에서 {round_number}회 방송을 찾지 못했습니다")


def download(broadcast, target):
    """방송 끝 115초만 받는다."""
    key, length, _ = broadcast
    _youtube("--js-runtimes", "deno", "-f", "bv[height<=1080][vcodec^=avc1]/bv[height<=1080]", "--download-sections",
             f"*{max(0, length - TAIL - 30):.0f}-{length:.0f}", "-o", str(target), f"https://www.youtube.com/watch?v={key}")
    return target


# ---------------------------------------------------------------- 화면 읽기
def frames(path):
    """영상 끝에서 구멍이 있는 오른쪽 칸을 초마다 10장씩 (장, 350, 420, 3)"""
    cut = "fps=10,crop=iw*840/1920:ih*700/1080:iw*980/1920:ih*90/1080,scale=420:350:flags=area"
    run = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-sseof", f"-{TAIL}", "-i", str(path), "-an", "-vf", cut,
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    if run.returncode or not run.stdout:
        raise RuntimeError("영상을 읽지 못했습니다: " + run.stderr.decode("utf-8", "replace").strip()[-200:])
    return np.frombuffer(run.stdout, np.uint8).reshape(-1, 350, 420, 3)


def _spans(flag, gap):
    """참이 이어진 [시작, 끝) 구간들. gap 장보다 짧은 끊김은 잇는다."""
    out = []
    for first, last in np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0])).reshape(-1, 2).tolist():
        if out and first - out[-1][1] <= gap:
            out[-1][1] = last
        else:
            out.append([first, last])
    return out


def drawing(view):
    """추첨 화면(구멍 위 덮개가 보이는 가장 긴 구간)만 잘라, 공이 구멍에 걸려 있던 일곱 번의 [시작, 끝) 과 함께 준다."""
    lid = view[:, 7:63:7, 126:280:7].reshape(len(view), -1).astype(np.int16)  # 구멍 위 회색 덮개
    same = np.abs(lid - np.median(lid[60:430], 0)).mean(1) < 12
    spans = _spans(same, 8)
    if not spans:
        raise ValueError("추첨 화면을 찾지 못했습니다")
    first, last = max(spans, key=lambda span: span[1] - span[0])
    view = view[first:last]
    hole = view[:, 125:192, 175:241].reshape(len(view), -1, 3).astype(np.int16)
    high, low = hole.max(2), hole.min(2)
    painted = ((high - low > 70) | (high < 70)).mean(1)  # 구멍 자리에서 공 색을 띤 화소의 몫
    held = painted > np.percentile(painted[10:], 15) + 0.055
    held[:10] = False  # 화면이 바뀌는 사이
    held = [span for span in _spans(held, 2) if span[1] - span[0] >= 14]
    if len(held) != 7:
        raise ValueError(f"공이 뽑힌 때를 일곱 번이 아니라 {len(held)}번 찾았습니다")
    return view, held


def hole_place(view, held):
    """구멍에 걸린 공의 가운데와 반지름 (x, y, r)"""
    empty = np.median([view[first - 1] for first, _ in held], 0)[90:225, 130:285]
    found = []
    for first, last in held:
        for i in range(first + 3, last - 3, 2):
            change = np.abs(view[i, 90:225, 130:285].astype(np.int16) - empty).max(2).clip(0, 90).astype(np.uint8) * 2
            circle = cv2.HoughCircles(cv2.GaussianBlur(change, (7, 7), 0), cv2.HOUGH_GRADIENT, 2, 200, param1=80, param2=12,
                                      minRadius=28, maxRadius=56)
            if circle is not None:
                found.append(circle[0, 0])
    if len(found) < 20:
        raise ValueError("구멍의 자리를 찾지 못했습니다")
    x, y, radius = np.median(found, 0)
    return float(x) + 130, float(y) + 90, float(radius)


def drawn_colors(view, held, place, numbers):
    """뽑힌 일곱 공의 색을 뽑힌 차례로. 당첨번호를 알므로, 그 색들을 늘어놓는 방법 가운데 화면과 가장 가까운 것을 고른다."""
    x, y = int(place[0]), int(place[1])
    seen = np.array([np.median(view[a + 4 : b - 4, y - 22 : y + 22, x - 22 : x + 22].reshape(-1, 3), 0) for a, b in held])
    far = np.linalg.norm(seen[:, None] - _PAINT, axis=2)  # (일곱 공, 다섯 색)
    main, bonus = [(n - 1) // 10 for n in numbers[:6]], (numbers[6] - 1) // 10
    ways = [(*way, bonus) for way in set(permutations(main))]
    return list(min(ways, key=lambda way: far[np.arange(7), way].sum()))


def _start(sheet, held, depth):
    """공이 뜨기 시작한 장면과 빈 배경"""
    part = sheet[:, 4 : depth - 2 : 2, 30:190:2].astype(np.int16)
    busy = ((part.max(3) - part.min(3)) > 75).mean((1, 2)) * 100
    rest, normal = np.sort(busy[3:])[:8].mean(), np.median(busy[held[0][0] : held[-1][1]])
    up = busy > rest + max(0.15 * (normal - rest), 1)
    start = next((i for i in range(3, held[0][0]) if up[i : i + 4].all()), 0)
    if start >= 9:
        return start, np.median(sheet[max(3, start - 25) : start - 2], 0)
    # 빈 장면이 없으면 화소마다 가장 흔한 밝기를 배경으로 본다.
    shots = sheet[held[0][0] : held[-1][1]]
    level = (shots.astype(np.float32).mean(3) / 8).astype(np.uint8)
    often = np.stack([(level == k).sum(0) for k in range(32)]).astype(np.float32)
    best = (often + (np.roll(often, 1, 0) + np.roll(often, -1, 0)) * 0.5).argmax(0)
    match = (level == best)[..., None]
    return start, (shots * match).sum(0) / np.maximum(match.sum(0), 1)


def find_balls(eye, sheet, sure=0.4):
    """장면마다 찾은 공: 장면 번호, 구멍에서의 거리, 색, 색의 또렷함"""
    when, away, color, clear = [], [], [], []
    for i, image in enumerate(sheet):
        eye.setInput(cv2.dnn.blobFromImage(image, 1 / 255))
        raw = eye.forward()[0]
        here = 1 / (1 + np.exp(-raw[0]))
        rows, columns = np.nonzero((cv2.dilate(here, np.ones((3, 3))) == here) & (here > sure))
        chance = np.exp(raw[1:, rows, columns] - raw[1:, rows, columns].max(0))
        when += [i] * len(rows)
        away += np.hypot(columns * 4 + 1.5 - WIDE / 2, rows * 4 + 1.5 - 2).tolist()
        color += chance.argmax(0).tolist()
        clear += (chance.max(0) / chance.sum(0)).tolist()
    return np.array(when), np.array(away), np.array(color), np.array(clear)


def count(path, numbers):
    """영상 하나를 세어 쌓을 기록으로 만든다. numbers 는 당첨번호 여섯 개와 보너스다."""
    view, held = drawing(frames(path))
    place = hole_place(view, held)
    drawn = drawn_colors(view, held, place, numbers)
    x, y, radius = place
    scale, top = 20 / radius, y + 0.9 * radius
    move = np.float32([[scale, 0, -(x - WIDE / 2 / scale) * scale], [0, scale, -top * scale]])
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    sheet = np.array([cv2.warpAffine(image, move, (WIDE, DEEP), flags=how) for image in view])
    start, empty = _start(sheet, held, int((350 - top) * scale))
    when, away, color, clear = find_balls(cv2.dnn.readNetFromONNX(str(EYE)), sheet)
    use = (when >= start + 20) & (when < held[6][0]) & (away <= NEAR)
    for first, _ in held:  # 공이 뽑히는 순간의 앞뒤 1.5초는 구멍 앞이 어지러워 뺀다.
        use &= (when < first - 15) | (when >= first + 15)
    stage = sum((when >= first).astype(int) for first, _ in held)  # 그때까지 뽑힌 공의 수
    seen = np.zeros((7, 5), int)
    np.add.at(seen, (stage[use], color[use]), 1)
    if seen.sum() < 150:
        raise ValueError(f"구멍 앞에서 공을 {seen.sum()}번밖에 찾지 못했습니다")
    light = empty[20 : int((350 - top) * scale) - 4, 20:200].reshape(-1, 3).mean(0)
    return {"drawn": [int(c) for c in drawn], "seen": seen.tolist(),
            "screen": [*(round(float(v), 1) for v in light), round(100 * float(np.median(clear)), 3)]}


# ---------------------------------------------------------------- 실행
def main(argv=None):
    from datetime import datetime

    from src.core.db_manager import DatabaseManager

    parser = argparse.ArgumentParser(description="추첨 방송에서 구멍 앞에 온 공의 색을 세어 쌓는다")
    parser.add_argument("round", nargs="?", type=int, help="회차. 비우면 아직 세지 않은 회차")
    parser.add_argument("video", nargs="?", help="저장해 둔 영상 파일")
    asked = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("watch_broadcast")
    cv2.setNumThreads(1)
    if os.name == "nt":  # 다른 일을 방해하지 않게 가장 낮은 우선순위로 돌린다.
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
    db = DatabaseManager()
    draws = {int(r): [int(n) for n in numbers] for r, numbers in db.get_numbers_with_bonus()}
    days = {int(r): str(day)[:10] for r, _, day in db.get_all_numbers()}
    done = broadcast_watch.load()["rounds"]
    # 전에 받지 못한 회차도 다시 센다. 밀린 것이 많으면 새 회차부터 한다.
    missing = [r for r in sorted(draws) if r >= broadcast_watch.FIRST and str(r) not in done]
    todo = [asked.round] if asked.round else missing[-MOST:]
    broadcasts, failed = None, 0
    for round_number in todo:
        saved = Path(asked.video) if asked.video else SAVED / f"{round_number}.mp4"
        try:
            with tempfile.TemporaryDirectory() as folder:
                if not saved.exists():
                    broadcasts = recent_broadcasts() if broadcasts is None else broadcasts
                    day = datetime.strptime(days[round_number], "%Y-%m-%d")
                    saved = download(find_broadcast(broadcasts, round_number, day), Path(folder) / f"{round_number}.mp4")
                    time.sleep(5)
                record = count(saved, draws[round_number])
            broadcast_watch.add(round_number, record)
            log.info("%s회: 구멍 앞에 온 공 %s번을 셈", round_number, sum(map(sum, record["seen"])))
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
            failed += 1
            log.error("%s회를 세지 못했습니다: %s. 방송을 저장해 %s 로 두고 다시 돌리면 됩니다", round_number, error,
                      SAVED / f"{round_number}.mp4")
            if broadcasts is None and not saved.exists():
                break  # 목록도 받지 못했으면 다음 회차도 막힌다.
    found = broadcast_watch.measure()
    log.info(broadcast_watch.describe(found))
    if found["on"] and os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, broadcast_watch.describe(found), "로또 공 지켜보기", 0x40030)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
