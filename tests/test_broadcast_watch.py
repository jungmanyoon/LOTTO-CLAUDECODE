"""방송 영상에서 센 공의 색으로 흠을 지켜보는 장치의 시험."""
from datetime import datetime
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import broadcast_watch as watch

pytestmark = pytest.mark.unit


def filmed(count, seed, flaw=None, first=watch.FIRST, every=1):
    """count 회차의 가짜 기록. flaw=(색, 배율) 이면 every 회차마다 그 색이 그만큼 더(덜) 떠오르고 그만큼 더(덜) 뽑힌다."""
    g, rows = np.random.default_rng(seed), {}
    for round_number in range(first, first + count):
        left, light = np.array([10, 10, 10, 10, 5]), g.normal(0, 0.12, 5)
        pull = np.ones(5)
        if flaw and round_number % every == 0:
            pull[flaw[0]] = flaw[1]
        drawn, seen = [], []
        for _ in range(7):
            share = left * pull @ watch._MIXED * np.exp(light) * [1.3, 0.8, 1.1, 0.7, 1.2]  # 색마다 눈에 띄는 정도가 다르다
            seen.append(g.multinomial(110, share / share.sum()).tolist())
            color = int(g.choice(5, p=left * pull / (left * pull).sum()))
            drawn.append(color)
            left[color] -= 1
        screen = g.normal([170, 180, 175, 99.9], [20, 15, 15, 0.05]).tolist()
        rows[str(round_number)] = {"drawn": drawn, "seen": seen, "screen": screen}
    return rows


@pytest.fixture
def store(tmp_path):
    def save(*parts):
        path = tmp_path / "colors.json"
        path.write_text(json.dumps({"rounds": {k: v for part in parts for k, v in part.items()}}), encoding="utf-8")
        return str(path)

    return save


# ---------------------------------------------------------------- 판정
def test_fair_balls_stay_quiet(store):
    base = filmed(70, 1, first=watch.FIRST - 70)
    for seed in range(4):
        found = watch.measure(path=store(base, filmed(60, 10 + seed)))
        assert not found["on"] and found["value"] < watch.LIMIT and found["rounds"] == 60
    assert "조용함" in watch.describe(found)


@pytest.mark.parametrize("color,times,numbers", [(4, 1.5, range(41, 46)), (1, 0.55, range(11, 21)), (2, 1.5, range(21, 31))])
def test_a_flawed_color_rings_within_weeks_and_moves_its_numbers(store, color, times, numbers):
    path = store(filmed(70, 2, first=watch.FIRST - 70), filmed(5, 3), filmed(25, 4, (color, times), first=watch.FIRST + 5))
    found = watch.measure(path=path)
    assert found["on"] and watch.COLORS[color] in watch.describe(found)
    ratio = np.exp(found["weights"])
    inside = np.isin(np.arange(1, 46), numbers)
    assert np.ptp(ratio[inside]) == 0 and abs(np.log(ratio[inside][0] / times)) < 0.35
    assert abs(np.log(ratio[~inside])).max() < 0.1
    # 흠이 생기기 전까지의 기록만 보면 조용하다. 지난 회차의 후보를 다시 만들 때 뒷날의 기록을 쓰지 않는다.
    before = watch.measure(until=watch.FIRST + 4, path=path)
    assert not before["on"] and before["rounds"] == 5


def test_a_flaw_in_one_of_the_five_ball_sets_rings_too(store):
    found = watch.measure(path=store(filmed(70, 2, first=watch.FIRST - 70), filmed(60, 6, (2, 0.55), every=5)))
    color, times, often = found["flaw"]
    assert found["on"] and color == 2 and times < 0.8 and often == 0.2 and "다섯 주에 한 번꼴" in watch.describe(found)
    assert 0.8 < np.exp(found["weights"][25]) < 0.98  # 다음 주에 그 벌을 쓸지 모르므로 무게는 그만큼 작다


def test_the_watch_needs_a_base_and_at_least_one_new_round(store, tmp_path):
    only_base, short_base = [filmed(70, 1, first=watch.FIRST - 70)], [filmed(10, 1, first=watch.FIRST - 10), filmed(9, 1)]
    for path in (str(tmp_path / "none.json"), store(*only_base), store(*short_base)):
        found = watch.measure(path=path)
        assert not found["on"] and found["value"] is None and not found["weights"].any()
    assert "아직 센 회차가 없습니다" in watch.describe(watch.measure(path=str(tmp_path / "none.json")))


def test_records_are_kept_in_order_and_broken_files_count_as_empty(tmp_path):
    path = str(tmp_path / "colors.json")
    rows = filmed(3, 1, first=999)
    for round_number in (1001, 999, 1000, 999):
        watch.add(round_number, rows[str(round_number)], path)
    assert list(watch.load(path)["rounds"]) == ["999", "1000", "1001"] and watch.load(path)["rounds"] == rows
    for broken in ("", "[]", '{"rounds": 3}'):
        (tmp_path / "colors.json").write_text(broken, encoding="utf-8")
        assert watch.load(path) == {"rounds": {}}


def test_shipped_records_are_complete_and_quiet():
    rounds = {int(r): row for r, row in watch.load()["rounds"].items()}
    base = [r for r in rounds if r < watch.FIRST]
    assert len(base) >= 60
    for row in rounds.values():
        assert np.shape(row["seen"]) == (7, 5) and np.sum(row["seen"]) >= 150
        assert len(row["drawn"]) == 7 and len(row["screen"]) == 4
    # 기준 회차를 앞뒤 반으로 나눠 서로 지켜봐도 울리지 않는다.
    rows, half = [rounds[r] for r in sorted(base)], len(base) // 2
    for one, other in ((range(half), range(half, len(base))), (range(half, len(base)), range(half))):
        values = watch._watch(rows, list(one), list(other))
        assert (np.logaddexp.reduce(values, axis=1) - np.log(values.shape[1])).max() < watch.LIMIT


# ---------------------------------------------------------------- 세기 (opencv 가 있는 PC 에서만)
@pytest.fixture
def camera():
    pytest.importorskip("cv2")
    from src.scripts import watch_broadcast

    return watch_broadcast


BGR = {0: (45, 200, 235), 1: (190, 110, 30), 2: (50, 45, 205), 3: (50, 50, 50), 4: (70, 170, 60)}


def ball(image, x, y, radius, color):
    import cv2

    cv2.circle(image, (int(x), int(y)), int(radius), BGR[color], -1, cv2.LINE_AA)
    shine = tuple(min(255, c + 45) for c in BGR[color])
    cv2.circle(image, (int(x - radius * 0.3), int(y - radius * 0.3)), int(radius * 0.35), shine, -1, cv2.LINE_AA)


def fake_draw(numbers, seed=0):
    """추첨 화면을 흉내 낸 그림들: 회색 덮개 아래 구멍에 공이 일곱 번 걸리고, 그 아래로 공이 떠다닌다."""
    g, shots = np.random.default_rng(seed), []
    colors = [(n - 1) // 10 for n in numbers]
    for i in range(520):
        image = np.full((350, 420, 3), 170, np.uint8)
        image[:90, 120:300] = (120, 122, 124)
        turn, inside = divmod(i - 60, 60)
        if i > 30:
            for _ in range(4):
                ball(image, g.uniform(120, 300), g.uniform(225, 320), 36, int(g.integers(5)))
        if 0 <= turn < 7 and 20 <= inside < 45:
            ball(image, 208, 160, 36, colors[turn])
        shots.append(image)
    return np.array(shots)


def test_the_drawn_balls_are_read_from_the_picture(camera):
    numbers = [3, 14, 25, 36, 44, 27, 12]
    view, held = camera.drawing(fake_draw(numbers))
    assert len(held) == 7 and all(24 <= last - first <= 28 for first, last in held)
    x, y, radius = camera.hole_place(view, held)
    assert abs(x - 208) < 3 and abs(y - 160) < 3 and abs(radius - 36) < 3
    assert camera.drawn_colors(view, held, (x, y, radius), sorted(numbers[:6]) + numbers[6:]) == [(n - 1) // 10 for n in numbers]
    with pytest.raises(ValueError, match="일곱 번이 아니라"):
        camera.drawing(fake_draw(numbers)[:300])


def test_balls_near_the_hole_are_found_with_their_colors(camera):
    import cv2

    eye, right, missed = cv2.dnn.readNetFromONNX(str(camera.EYE)), 0, 0
    for color in range(5):
        for x in (60, 110, 160):
            sheet = np.full((1, camera.DEEP, camera.WIDE, 3), 170, np.uint8)
            ball(sheet[0], x, 40, 20, color)
            when, away, found, clear = camera.find_balls(eye, sheet)
            near = np.abs(away - np.hypot(x - 110, 38)) < 8
            missed += not near.any()
            right += near.any() and found[near][clear[near].argmax()] == color
    assert missed <= 2 and right >= 11


def test_the_right_broadcast_is_found_even_when_its_title_is_wrong(camera, monkeypatch):
    listed = ("a\t329\tPension Lottery 346th Winning Numbers, December 19, 2026\n"
              "b\t417\tLotto 6/45 1142nd Winning Numbers November 28, 2026\n"
              "c\t419\t제1255회 로또 당첨번호 2026년 12월 19일\nd\tNA\tLotto 6/45 1256 live\n")
    monkeypatch.setattr(camera, "_youtube", lambda *options, **_: listed)
    shown = camera.recent_broadcasts()
    assert [row[0] for row in shown] == ["b", "c"]
    assert camera.find_broadcast(shown, 1252, datetime(2026, 11, 28))[0] == "b"
    assert camera.find_broadcast(shown, 1255, datetime(2026, 12, 19))[0] == "c"
    with pytest.raises(RuntimeError, match="1256회"):
        camera.find_broadcast(shown, 1256, datetime(2026, 12, 26))


@pytest.fixture
def weekly(camera, monkeypatch, tmp_path, store):
    path = store(filmed(70, 1, first=watch.FIRST - 70))
    monkeypatch.setattr(watch, "PATH", path)
    monkeypatch.setattr(camera, "SAVED", tmp_path / "saved")
    monkeypatch.setattr(camera.time, "sleep", lambda _: None)
    if camera.os.name == "nt":
        import ctypes

        window = SimpleNamespace(MessageBoxW=lambda *text: told.append(text[1]))
        system = SimpleNamespace(kernel32=SimpleNamespace(SetPriorityClass=lambda *_: 1), user32=window)
        monkeypatch.setattr(ctypes, "windll", system)
    told, asked = [], []
    rounds = [(r, "1,2,3,4,5,6", f"2026-12-{r - 1230:02}") for r in range(watch.FIRST - 2, watch.FIRST + 5)]
    numbers = [(r, tuple(range(1, 8))) for r, _, _ in rounds]
    db = SimpleNamespace(get_numbers_with_bonus=lambda: numbers, get_all_numbers=lambda: rounds)
    monkeypatch.setattr("src.core.db_manager.DatabaseManager", lambda: db)
    monkeypatch.setattr(camera, "recent_broadcasts", lambda: asked.append("list") or ["list"])
    monkeypatch.setattr(camera, "find_broadcast", lambda broadcasts, round_number, day: (round_number, 400.0, str(day.date())))
    monkeypatch.setattr(camera, "download", lambda broadcast, target: asked.append(broadcast[0]) or target)
    new = filmed(10, 5)
    monkeypatch.setattr(camera, "count", lambda video, numbers: new[str(int(video.stem))])
    return SimpleNamespace(run=camera.main, asked=asked, told=told, camera=camera, saved=tmp_path / "saved")


def test_weekly_run_counts_only_the_missing_rounds(weekly):
    assert weekly.run([]) == 0
    assert weekly.asked == ["list", watch.FIRST + 2, watch.FIRST + 3, watch.FIRST + 4]  # 한 번에 세 회차까지
    assert watch.measure()["rounds"] == 3 and weekly.told == []
    weekly.asked.clear()
    assert weekly.run([]) == 0 and weekly.asked == ["list", watch.FIRST, watch.FIRST + 1]  # 밀린 회차는 다음에 센다
    weekly.asked.clear()
    assert weekly.run([]) == 0 and weekly.asked == [] and watch.measure()["rounds"] == 5  # 다 셌으면 새로 받지 않는다


def test_a_round_that_failed_is_tried_again(weekly, monkeypatch):
    video, count = watch.FIRST + 3, weekly.camera.count
    monkeypatch.setattr(weekly.camera, "count", lambda path, numbers: (_ for _ in ()).throw(ValueError("흐린 영상"))
                        if int(path.stem) == video else count(path, numbers))
    assert weekly.run([]) == 1 and str(video) not in watch.load()["rounds"] and str(video + 1) in watch.load()["rounds"]
    monkeypatch.setattr(weekly.camera, "count", count)
    weekly.asked.clear()
    assert weekly.run([]) == 0 and video in weekly.asked and str(video) in watch.load()["rounds"]


def test_a_saved_video_is_used_first_and_a_block_stops_the_run(weekly, monkeypatch, caplog):
    weekly.saved.mkdir()
    (weekly.saved / f"{watch.FIRST + 2}.mp4").write_bytes(b"video")

    def blocked():
        weekly.asked.append("list")
        raise RuntimeError("Sign in to confirm you're not a bot")

    monkeypatch.setattr(weekly.camera, "recent_broadcasts", blocked)
    assert weekly.run([]) == 1
    assert weekly.asked == ["list"] and str(watch.FIRST + 2) in watch.load()["rounds"]  # 막히면 한 번만 묻고 멈춘다
    assert "not a bot" in caplog.text and str(weekly.saved) in caplog.text


def test_the_person_is_told_when_it_rings(weekly, monkeypatch):
    weights = np.repeat([0, 0, 0, 0, np.log(1.4)], [10, 10, 10, 10, 5])
    loud = {"on": True, "value": 20.0, "limit": 18.0, "rounds": 6, "weights": weights, "flaw": (4, 1.4, 1.0)}
    monkeypatch.setattr(watch, "measure", lambda: loud)
    assert weekly.run([]) == 0
    if weekly.camera.os.name == "nt":
        assert len(weekly.told) == 1 and "초록 공이 구멍 앞에 평소의 1.4배" in weekly.told[0]
