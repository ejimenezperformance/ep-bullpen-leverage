"""Known-answer checks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bullpen as B  # noqa: E402
import pull_pbp as PB  # noqa: E402


def bullpen(rng, assign):
    """6 relievers with known quality, 3,000 PAs with random LI; assign = 'perfect' | 'random' | 'reversed'."""
    q_of = np.array([-0.06, -0.03, -0.01, 0.01, 0.03, 0.06])
    counts = np.array([600, 550, 500, 500, 450, 400])
    LI = rng.lognormal(0, 0.7, counts.sum())
    pitcher = np.repeat(np.arange(6), counts)
    if assign == "perfect":
        order = np.argsort(-LI)           # highest LI first, to the best pitcher (index 0 has lowest q)
    elif assign == "reversed":
        order = np.argsort(LI)
    else:
        order = rng.permutation(len(LI))
    LI_assigned = np.empty_like(LI)
    LI_assigned[np.arange(len(LI))] = LI[order]
    return LI_assigned, q_of[pitcher], pitcher


def test_efficiency_perfect_random_reversed():
    rng = np.random.default_rng(0)
    assert abs(B.efficiency(*bullpen(rng, "perfect"))["E"] - 1) < 1e-9
    e_rand = [B.efficiency(*bullpen(rng, "random"))["E"] for _ in range(50)]
    assert abs(np.mean(e_rand)) < 0.05
    # the worst possible sort is not exactly -1 unless the LI distribution is symmetric; it must be clearly negative
    assert B.efficiency(*bullpen(rng, "reversed"))["E"] < -0.5


def test_wins_lost_is_zero_for_perfect_sort():
    rng = np.random.default_rng(1)
    r = B.efficiency(*bullpen(rng, "perfect"))
    assert abs(r["wins_lost_vs_perfect"]) < 1e-9 and r["wins_vs_random"] > 0


def _play(inn, top, idx, outs_after, pitcher, away, home, on1=False, on2=False, on3=False):
    m = {"pitcher": {"id": pitcher, "fullName": str(pitcher)}}
    if on1: m["postOnFirst"] = {"id": 1}
    if on2: m["postOnSecond"] = {"id": 2}
    if on3: m["postOnThird"] = {"id": 3}
    return {"about": {"inning": inn, "isTopInning": top, "atBatIndex": idx, "isComplete": True},
            "matchup": m, "count": {"outs": outs_after}, "result": {"awayScore": away, "homeScore": home, "eventType": "x"}}


def test_parse_tracks_state_and_relievers():
    game = {"game_pk": 1, "season": 2025, "date": "2025-04-01", "away": "A", "home": "H"}
    plays = [
        _play(1, True, 0, 0, 10, 0, 0, on1=True),        # single
        _play(1, True, 1, 1, 10, 0, 0, on2=True),        # productive out, runner to 2nd
        _play(1, True, 2, 3, 10, 0, 0),                  # double play ends the half
        _play(1, False, 3, 3, 20, 0, 0),
        _play(10, True, 4, 1, 11, 1, 0, on3=True),       # extra inning, new pitcher for H
    ]
    rows = PB.parse(game, {"allPlays": plays})
    st = [(r["outs"], r["bases"]) for r in rows]
    assert st == [(0, 0), (0, 1), (1, 2), (0, 0), (0, 2)]   # ghost runner on 2nd in the 10th
    assert [r["reliever"] for r in rows] == [False, False, False, False, True]
    assert rows[4]["fld_team"] == "H" and rows[4]["bat_diff"] == 0


def test_delta_we_end_of_game_uses_result():
    class Flat:
        def predict_proba(self, X):
            return np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])
    d = pd.DataFrame({"game_pk": [1], "idx": [0], "inning": [9], "top": [False], "outs": [2], "bases": [0],
                      "bat_diff": [0], "final_away": [0], "final_home": [1]})
    assert B.delta_we(Flat(), d)[0] == 0.5           # walk-off: WE goes 0.5 -> 1
