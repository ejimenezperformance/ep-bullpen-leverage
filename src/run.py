"""Run the pre-registered analysis."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

import bullpen as B

OUT = B.ROOT / "output"
rng = np.random.default_rng(2026)


def ci(a):
    return [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]


def main():
    OUT.mkdir(exist_ok=True)
    res = {}
    d = B.load_pa()

    # --- win expectancy: held-out calibration on 2026, then fit on all seasons
    m_tr = B.fit_we(d[d.season < 2026])
    te = d[d.season == 2026]
    p, y = B.we(m_tr, te), B.bat_win(te)
    bins = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
    cal = pd.DataFrame({"pred": p, "obs": y}).groupby(bins, observed=True).agg(pred=("pred", "mean"), obs=("obs", "mean"), n=("obs", "size"))
    res["we_holdout_2026"] = {"brier": round(float(np.mean((p - y) ** 2)), 4),
                              "brier_coinflip": 0.25, "max_calibration_gap": round(float((cal.pred - cal.obs).abs().max()), 3)}
    cal.to_csv(OUT / "we_calibration_2026.csv")
    model = B.fit_we(d)
    reg, scale = B.fit_li(model, d)
    d["we"], d["li"] = B.we(model, d), B.li(reg, scale, d)

    # --- sanity checks on known states
    def st(inning, top, outs, bases, diff):
        return pd.DataFrame({"inning": [inning], "top": [top], "outs": [outs], "bases": [bases], "bat_diff": [diff]})
    checks = {
        "WE bottom 9, tied, 0 out, empty": float(B.we(model, st(9, False, 0, 0, 0))[0]),
        "WE top 1, tied, 0 out, empty": float(B.we(model, st(1, True, 0, 0, 0))[0]),
        "WE top 7, batting team up 3": float(B.we(model, st(7, True, 0, 0, 3))[0]),
        "LI bottom 9, tied, 0 out, empty": float(B.li(reg, scale, st(9, False, 0, 0, 0))[0]),
        "LI bottom 9, down 1, 2 out, bases loaded": float(B.li(reg, scale, st(9, False, 2, 7, -1))[0]),
        "LI top 9, batting team down 3, 0 out, empty (save situation, 3-run lead)": float(B.li(reg, scale, st(9, True, 0, 0, -3))[0]),
        "LI top 8, tied, 0 out, empty": float(B.li(reg, scale, st(8, True, 0, 0, 0))[0]),
        "LI top 6, batting team down 7": float(B.li(reg, scale, st(6, True, 0, 0, -7))[0]),
    }
    res["state_checks"] = {k: round(v, 3) for k, v in checks.items()}
    mono_diff = np.all(np.diff(B.we(model, pd.concat([st(7, True, 1, 0, k) for k in range(-6, 7)]))) >= -0.01)
    mono_outs = np.all(np.diff(B.we(model, pd.concat([st(7, True, k, 3, 0) for k in range(3)]))) <= 0.01)
    res["we_monotone_in_lead"], res["we_falls_with_outs"] = bool(mono_diff), bool(mono_outs)

    # --- reliever PAs with quality
    q = B.quality()
    r = d[d.reliever].copy()
    r = r.merge(q.rename(columns={"player_id": "pitcher", "year": "season"}), on=["pitcher", "season"], how="left")
    qprev = q.assign(year=q.year + 1).rename(columns={"player_id": "pitcher", "year": "season", "q": "q_prev"})
    r = r.merge(qprev, on=["pitcher", "season"], how="left")
    res["share_reliever_pa_with_quality"] = round(float(r.q.notna().mean()), 4)
    r["q"] = r.q.fillna(0.0)
    r["q_prev"] = r.q_prev.fillna(0.0)
    r.to_parquet(OUT / "reliever_pa.parquet", index=False)

    def team_table(df, qcol="q"):
        rows = []
        for (s, t), g in df.groupby(["season", "fld_team"]):
            e = B.efficiency(g.li.to_numpy(), g[qcol].to_numpy(), g.pitcher.to_numpy())
            rows.append({"season": s, "team": t, **e, "avg_li": float(g.li.mean())})
        return pd.DataFrame(rows)

    tt = team_table(r)
    tt_prev = team_table(r, "q_prev")
    tt.to_csv(OUT / "team_seasons.csv", index=False)
    tt_prev.to_csv(OUT / "team_seasons_prev_quality.csv", index=False)

    # --- H1: league mean E > 0, bootstrap over games within season
    groups = {k: [(gg.li.to_numpy(), gg.q.to_numpy()) for _, gg in g.groupby("game_pk")] for k, g in r.groupby(["season", "fld_team"])}
    games_by_season = {s: sorted(r[r.season == s].game_pk.unique()) for s in B.SEASONS}
    per_ts_game = {k: {gp: (gg.li.to_numpy(), gg.q.to_numpy()) for gp, gg in g.groupby("game_pk")} for k, g in r.groupby(["season", "fld_team"])}
    draws = []
    for _ in range(2000):
        es = []
        for s in B.SEASONS:
            pick = rng.choice(games_by_season[s], len(games_by_season[s]))
            for (ss, t), gm in per_ts_game.items():
                if ss != s:
                    continue
                parts = [gm[g] for g in pick if g in gm]
                if not parts:
                    continue
                L = np.concatenate([a for a, _ in parts]); Q = np.concatenate([b for _, b in parts])
                es.append(B.efficiency(L, Q, None)["E"])
        draws.append(np.nanmean(es))
    res["H1"] = {"mean_E": round(float(tt.E.mean()), 3), "ci95": ci(draws),
                 "label": "CONFIRMED" if np.percentile(draws, 2.5) > 0 else "NOT CONFIRMED",
                 "mean_E_prev_quality": round(float(tt_prev.E.mean()), 3)}

    # --- H2: split-half (odd vs even team games)
    halves = []
    for (s, t), g in r.groupby(["season", "fld_team"]):
        order = {gp: i for i, gp in enumerate(sorted(g.game_pk.unique(), key=lambda x: (g.loc[g.game_pk == x, "date"].iloc[0], x)))}
        par = g.game_pk.map(order) % 2
        e0 = B.efficiency(g.li[par == 0].to_numpy(), g.q[par == 0].to_numpy(), None)["E"]
        e1 = B.efficiency(g.li[par == 1].to_numpy(), g.q[par == 1].to_numpy(), None)["E"]
        halves.append((s, t, e0, e1))
    h = pd.DataFrame(halves, columns=["season", "team", "E_odd", "E_even"])
    r2 = stats.pearsonr(h.E_odd, h.E_even)[0]
    bs = [stats.pearsonr(*h.sample(len(h), replace=True, random_state=int(rng.integers(1e9)))[["E_odd", "E_even"]].T.to_numpy())[0] for _ in range(2000)]
    res["H2"] = {"r_split_half": round(float(r2), 3), "ci95": ci(bs), "n": len(h),
                 "spearman_brown_full_season": round(float(2 * r2 / (1 + r2)), 3),
                 "label": "CONFIRMED" if np.percentile(bs, 2.5) > 0 else "NOT CONFIRMED"}

    # --- H3: year to year
    yy = tt.merge(tt.assign(season=tt.season - 1)[["season", "team", "E"]].rename(columns={"E": "E_next"}), on=["season", "team"])
    r3 = stats.pearsonr(yy.E, yy.E_next)[0]
    teams = yy.team.unique()
    bs3 = []
    for _ in range(2000):
        pick = rng.choice(teams, len(teams))
        s = pd.concat([yy[yy.team == t] for t in pick])
        bs3.append(stats.pearsonr(s.E, s.E_next)[0])
    res["H3"] = {"r_year_to_year": round(float(r3), 3), "ci95": ci(bs3), "n_pairs": len(yy),
                 "label": "CONFIRMED" if np.percentile(bs3, 2.5) > 0 else "NOT CONFIRMED"}

    # --- rankings
    pooled = []
    for t, g in r.groupby("fld_team"):
        A = R_ = P_ = 0.0
        for s, gs in g.groupby("season"):
            e = B.efficiency(gs.li.to_numpy(), gs.q.to_numpy(), None)
            A += e["A"]; R_ += e["R"]; P_ += e["P"]
        pooled.append({"team": t, "E_pooled": (R_ - A) / (R_ - P_), "wins_vs_random_per_season": 0.1 * (R_ - A) / 4,
                       "wins_lost_vs_perfect_per_season": 0.1 * (A - P_) / 4})
    pooled = pd.DataFrame(pooled).sort_values("E_pooled", ascending=False)
    med_cost = pooled.wins_lost_vs_perfect_per_season.median()
    pooled["wins_vs_median_team_per_season"] = med_cost - pooled.wins_lost_vs_perfect_per_season
    pooled.round(3).to_csv(OUT / "ranking_pooled.csv", index=False)

    # --- where it fails: best two relievers by q (min 100 reliever PAs) vs the rest
    use = r.groupby(["season", "fld_team", "pitcher"]).agg(n=("li", "size"), q=("q", "first"), li=("li", "mean"),
                                                         low=("li", lambda x: (x < 0.85).mean()), high=("li", lambda x: (x >= 1.5).mean()),
                                                         name=("pitcher_name", "first")).reset_index()
    use = use[use.n >= 100]
    use["rank"] = use.groupby(["season", "fld_team"]).q.rank(method="first")
    use["group"] = np.where(use["rank"] <= 2, "best two", "others")
    w = use.groupby("group").apply(lambda g: pd.Series({"avg_li": np.average(g.li, weights=g.n), "share_low": np.average(g.low, weights=g.n),
                                                        "share_high": np.average(g.high, weights=g.n), "n_relievers": len(g)}))
    res["best_two_vs_others"] = w.round(3).to_dict(orient="index")
    use.to_csv(OUT / "reliever_usage.csv", index=False)

    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(pooled.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
