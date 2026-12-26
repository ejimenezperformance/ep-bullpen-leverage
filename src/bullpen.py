"""Win expectancy, leverage index, reliever quality and allocation efficiency. Implements PREREGISTRATION.md."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SEASONS = (2023, 2024, 2025, 2026)
TEAM_ALIASES = {"Oakland Athletics": "Athletics"}
FEATS = ["inn", "top", "outs", "b1", "b2", "b3", "diff"]


def load_pa(raw: Path = RAW) -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(raw / f"pa_{s}.parquet") for s in SEASONS], ignore_index=True)
    d["fld_team"] = d.fld_team.replace(TEAM_ALIASES)
    return d.sort_values(["game_pk", "idx"]).reset_index(drop=True)


def state(d: pd.DataFrame) -> pd.DataFrame:
    b = d.bases.to_numpy().astype(int)
    return pd.DataFrame({"inn": d.inning.clip(upper=10), "top": d.top.astype(int), "outs": d.outs,
                         "b1": b & 1, "b2": (b >> 1) & 1, "b3": (b >> 2) & 1,
                         "diff": d.bat_diff.clip(-8, 8)})


def bat_win(d: pd.DataFrame) -> np.ndarray:
    away_won = d.final_away > d.final_home
    return np.where(d.top, away_won, ~away_won).astype(int)


def fit_we(d: pd.DataFrame) -> HistGradientBoostingClassifier:
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, random_state=0)
    return m.fit(state(d)[FEATS], bat_win(d))


def we(model, d: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(state(d)[FEATS])[:, 1]


def delta_we(model, d: pd.DataFrame) -> np.ndarray:
    """Absolute change in the batting team's WE over each PA: to the next PA's start state
    (flipped to this team's view when the half-inning changes), or to 0/1 at the end of the game."""
    w = we(model, d)
    nxt_same_game = d.game_pk.shift(-1).eq(d.game_pk).to_numpy()
    same_half = nxt_same_game & d.top.shift(-1).eq(d.top).to_numpy() & d.inning.shift(-1).eq(d.inning).to_numpy()
    w_next = np.roll(w, -1)
    after = np.where(same_half, w_next, np.where(nxt_same_game, 1 - w_next, bat_win(d)))
    return np.abs(after - w)


def fit_li(model, d: pd.DataFrame):
    """LI = smoothed mean |dWE| of a state / league mean |dWE|."""
    dw = delta_we(model, d)
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, random_state=0)
    reg.fit(state(d)[FEATS], dw)
    scale = float(np.mean(reg.predict(state(d)[FEATS])))
    return reg, scale


def li(reg, scale, d: pd.DataFrame) -> np.ndarray:
    return reg.predict(state(d)[FEATS]) / scale


def quality(raw: Path = RAW, k: float = 200, woba_scale: float = 1.24) -> pd.DataFrame:
    """Runs allowed per PA vs league from regressed xwOBA (lower is better)."""
    rows = []
    for y in range(2022, 2027):
        f = raw / f"quality_{y}.csv"
        if not f.exists():
            continue
        q = pd.read_csv(f)
        q = q[q.pa > 0]
        lg = np.average(q.xwoba.fillna(q.woba), weights=q.pa)
        x = q.xwoba.fillna(lg)
        q["q"] = ((x * q.pa + lg * k) / (q.pa + k) - lg) / woba_scale
        rows.append(q[["player_id", "year", "q"]])
    return pd.concat(rows, ignore_index=True)


def efficiency(LI: np.ndarray, q: np.ndarray, pitcher: np.ndarray) -> dict:
    """A = actual, R = random, P = perfect sort keeping each pitcher's PA count. Lower cost is better."""
    LI, q = np.asarray(LI, float), np.asarray(q, float)
    A = float(np.sum(LI * q))
    R = float(np.mean(LI) * np.sum(q))
    P = float(np.sum(np.sort(LI)[::-1] * np.sort(q)))       # highest LI matched with lowest (best) q
    denom = R - P
    E = (R - A) / denom if denom > 1e-12 else np.nan
    return {"A": A, "R": R, "P": P, "E": E, "wins_lost_vs_perfect": 0.1 * (A - P),
            "wins_vs_random": 0.1 * (R - A), "n_pa": len(LI)}
