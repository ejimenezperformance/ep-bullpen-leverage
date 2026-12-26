"""Download MLB Stats API play-by-play (regular season, final games) and parse one row per plate appearance
with the game state at its start."""
from __future__ import annotations

import concurrent.futures as cf
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
API = "https://statsapi.mlb.com/api/v1"
SEASONS = (2023, 2024, 2025, 2026)
S = requests.Session()


def get(url, **params):
    for attempt in range(4):
        try:
            r = S.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(url)


def schedule(season: int) -> pd.DataFrame:
    d = get(f"{API}/schedule", sportId=1, season=season, gameType="R")
    rows = []
    for day in d["dates"]:
        for g in day["games"]:
            if g["status"]["abstractGameState"] != "Final" or g["status"].get("detailedState") in ("Postponed", "Cancelled"):
                continue
            rows.append({"game_pk": g["gamePk"], "date": g["officialDate"], "season": season,
                         "away": g["teams"]["away"]["team"]["name"], "home": g["teams"]["home"]["team"]["name"]})
    return pd.DataFrame(rows).drop_duplicates("game_pk")


def bases_mask(m: dict) -> int:
    return (1 if m.get("postOnFirst") else 0) | (2 if m.get("postOnSecond") else 0) | (4 if m.get("postOnThird") else 0)


def parse(game: dict, pbp: dict) -> list[dict]:
    plays = [p for p in pbp.get("allPlays", []) if p.get("about", {}).get("isComplete")]
    if not plays:
        return []
    rows, starter = [], {}
    cur_half, outs, bases, away, home = None, 0, 0, 0, 0
    for p in plays:
        a, m = p["about"], p["matchup"]
        half = (a["inning"], a["isTopInning"])
        if half != cur_half:
            cur_half, outs = half, 0
            bases = 2 if a["inning"] >= 10 else 0          # automatic runner on second in extra innings
        fld = game["home"] if a["isTopInning"] else game["away"]
        pid = m["pitcher"]["id"]
        starter.setdefault(fld, pid)
        rows.append({
            "game_pk": game["game_pk"], "season": game["season"], "date": game["date"], "idx": a["atBatIndex"],
            "inning": a["inning"], "top": a["isTopInning"], "outs": outs, "bases": bases,
            "bat_diff": (away - home) if a["isTopInning"] else (home - away),
            "fld_team": fld, "pitcher": pid, "pitcher_name": m["pitcher"]["fullName"],
            "reliever": pid != starter[fld], "event": p["result"].get("eventType"),
        })
        outs = p["count"]["outs"]
        bases = bases_mask(m) if outs < 3 else 0
        away, home = p["result"]["awayScore"], p["result"]["homeScore"]
    for r in rows:
        r["final_away"], r["final_home"] = away, home
    return rows


def fetch_game(game: dict) -> list[dict]:
    return parse(game, get(f"{API}/game/{game['game_pk']}/playByPlay"))


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        out = RAW / f"pa_{season}.parquet"
        if out.exists():
            continue
        games = schedule(season)
        rows = []
        with cf.ThreadPoolExecutor(8) as ex:
            for i, res in enumerate(ex.map(fetch_game, games.to_dict("records"))):
                rows.extend(res)
                if i % 500 == 0:
                    print(season, i, len(games), file=sys.stderr)
        pd.DataFrame(rows).to_parquet(out, index=False)
        games.to_csv(RAW / f"games_{season}.csv", index=False)
        print(season, len(games), "games", len(rows), "PAs", file=sys.stderr)


if __name__ == "__main__":
    main()
