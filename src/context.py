"""Descriptive (pre-registered as 'where allocation fails'): who pitches in each game context."""
import numpy as np
import pandas as pd

import bullpen as B

OUT = B.ROOT / "output"
r = pd.read_parquet(OUT / "reliever_pa.parquet")
u = pd.read_csv(OUT / "reliever_usage.csv")
best = u[u.group == "best two"][["season", "fld_team", "pitcher"]].assign(best=True)
r = r.merge(best, on=["season", "fld_team", "pitcher"], how="left")
r["best"] = r.best.fillna(False).astype(bool)
lead = -r.bat_diff                       # fielding team's lead
r["ctx"] = np.select(
    [(r.inning >= 9) & lead.between(3, 4), (r.inning >= 9) & lead.between(1, 2),
     r.inning.between(6, 8) & (r.li >= 1.5), (lead >= 5) | (lead <= -4)],
    ["9th or later, lead of 3-4", "9th or later, lead of 1-2", "6th-8th, LI 1.5+", "blowout (lead 5+ or down 4+)"], "other")
t = r.groupby("ctx").agg(pa=("li", "size"), avg_li=("li", "mean"), share_by_best_two=("best", "mean"))
t["share_of_best_two_workload"] = r[r.best].ctx.value_counts(normalize=True)
t.round(3).to_csv(OUT / "context_usage.csv")
print(t.round(3))
