"""Reliever quality inputs: Baseball Savant season leaderboards (xwOBA allowed, batters faced), 2022-2026."""
import io
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
URL = "https://baseballsavant.mlb.com/leaderboard/custom"

for y in range(2022, 2027):
    out = RAW / f"quality_{y}.csv"
    if out.exists():
        continue
    r = requests.get(URL, params=dict(year=y, type="pitcher", filter="", min=0, selections="pa,xwoba,woba", chart="false",
                                      x="pa", y="pa", r="no", chartType="beeswarm", sort="pa", sortDir="desc", csv="true"), timeout=120)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig"))).drop_duplicates(["player_id", "year"])
    df.to_csv(out, index=False)
    print(y, len(df))
