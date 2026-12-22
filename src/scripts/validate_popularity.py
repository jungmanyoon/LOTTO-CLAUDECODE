# -*- coding: utf-8 -*-
"""몰림 추정이 실제 1등 게임 수를 맞히는지 앞으로만 채점한다.

50회마다 그 시점까지의 회차로만 다시 배우고, 다음 50회의 1등 조합에 몰림을 매긴다.
몰림이 낮은 순서로 다섯 묶음을 만들어 1등 게임 수를 '고르게 팔렸을 때의 기대'와 견준다.
자동 1등은 번호를 기계가 고르므로 몰림과 무관해야 한다. 자동에서도 갈리면 추정이 우연을 배운 것이다.

사용: python src/scripts/validate_popularity.py [--start 506]
"""

import argparse
import os
import sqlite3
import sys
from math import comb

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core import popularity

BLOCK = 50


def first_prize_games(path, rounds):
    """회차별 1등 게임 수: 전체, 자동, 수동(반자동 포함). 자동 여부를 모르면 NaN."""
    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(lotto_statistics)")}
        types = "first_auto, first_manual + first_semi" if "first_auto" in columns else "NULL, NULL"
        found = {row[0]: row[1:] for row in conn.execute(f"SELECT round, first_winners, {types} FROM lotto_statistics")}
    return np.array([[np.nan if value is None else value for value in found[r]] for r in rounds], dtype=float).T


def deviance(seen, expected):
    ratio = np.log(np.maximum(seen, 1e-9) / expected)
    return 2 * np.sum(np.where(seen > 0, seen * ratio, 0) - (seen - expected))


def walk_forward(rows, start):
    """start 회차부터, 그 앞의 회차로만 배운 모형이 매긴 1등 조합의 몰림. 앞 회차는 NaN."""
    means, overall, size = popularity.measure(rows)
    out = np.full(len(rows["round"]), np.nan)
    for first in range(start, rows["round"][-1] + 1, BLOCK):
        test = (rows["round"] >= first) & (rows["round"] < first + BLOCK)
        model = popularity.fit(means, overall, size, rows, use=rows["round"] < first)
        out[test] = popularity.crowding(rows["numbers"][test], model)
    return out


def report(rounds, crowd, games, expected, generator):
    total, auto, manual = games
    print(f"\n{rounds[0]}~{rounds[-1]}회 {len(rounds)}회차: 1등 게임 수의 흩어짐 "
          f"{1 - deviance(total, expected * crowd) / deviance(total, expected):.1%} 설명")
    print("몰림 낮은 순   회차  추정   1등 실제/기대 [95% 구간]     수동   자동")
    for part in np.array_split(np.argsort(crowd, kind="stable"), 5):
        picks = part[generator.integers(0, len(part), (4000, len(part)))]
        low, high = np.quantile(total[picks].sum(axis=1) / expected[picks].sum(axis=1), [0.025, 0.975])
        share = []
        for games_of in (manual, auto):
            known = np.isfinite(games_of)  # 자동 여부를 모르는 회차는 뺀다.
            rate = [games_of[at].sum() / expected[at].sum() if len(at) else np.nan
                    for at in (part[known[part]], np.flatnonzero(known))]
            share.append(rate[0] / rate[1])
        print(f"             {len(part):5d}  {crowd[part].mean():.2f}   {total[part].sum() / expected[part].sum():.2f} "
              f"[{low:.2f}, {high:.2f}]             {share[0]:.2f}   {share[1]:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=506, help="채점을 시작할 회차")
    args = parser.parse_args()
    path = os.path.join(ROOT, "data", "lotto_numbers.db")
    rows = popularity.training_rows(path)
    crowd = walk_forward(rows, args.start)
    games = first_prize_games(path, rows["round"])
    expected = rows["games"] / comb(45, 6)
    generator = np.random.default_rng(0)
    for first in sorted({args.start, max(args.start, rows["round"][-1] - 499)}):
        use = rows["round"] >= first
        report(rows["round"][use], crowd[use], games[:, use], expected[use], generator)


if __name__ == "__main__":
    main()
