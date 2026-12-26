# Pre-registration: do managers use their best relievers in the biggest moments?

Written and committed before the play-by-play data was downloaded. Only one game was fetched to confirm the fields.

## Decision question
How well does each club match reliever quality to game leverage, how many wins does a poor match cost,
and is good allocation a repeatable skill of an organization (so it can be learned), or noise?

## Data
- MLB Stats API play-by-play for every regular-season game, 2023–2026 (the pitch-clock era).
- Reliever quality from Baseball Savant season leaderboards (xwOBA allowed and batters faced).

## Leverage
- **Win expectancy (WE)** is estimated from the play-by-play itself: the batting team's chance to win given inning (1–9, 10+), half, outs, base state and run difference (clipped to ±8). It is a gradient-boosted classifier fit on all four seasons. Calibration is checked on one held-out season.
- **Leverage index (LI)** of a state is the average absolute change in WE over the plate appearance starting in that state, divided by the league average over all PAs (so the average PA has LI = 1).

## Reliever plate appearances and quality
- A reliever PA is any PA pitched by someone other than his team's first pitcher of that game.
- **Quality q** (runs allowed per PA vs league) = (regressed xwOBA allowed − league xwOBA) / 1.24, where xwOBA is regressed toward the league mean with 200 BF.
  - Main version: same season (what the pitcher was).
  - Robustness: previous season only (what the club could know in advance). Relievers without one are set to league average.

## Allocation measures, per team-season
- **Actual cost:** A = Σ over reliever PAs of LI × q of the pitcher.
- **Random benchmark:** R = (average reliever LI of that team) × Σ q over the same PAs.
- **Perfect sort:** P = the same PAs and the same number of PAs per pitcher, with the best pitchers placed in the highest-LI PAs.
- **Efficiency:** E = (R − A) / (R − P). E = 1 is the perfect sort, E = 0 is random, and below 0 is worse than random.
- **Wins lost** vs the perfect sort = 0.1 × (A − P) (about 10 runs per win at LI = 1).
  - This is a ceiling: real bullpens face fatigue, availability and platoon limits.
  - The realistic gap is therefore also reported, against the median team.

## Hypotheses and decision rules
| | Hypothesis | `CONFIRMED` if |
|:--|:--|:--|
| H1 | Clubs allocate better than random | league-wide mean E > 0, 95% CI excludes 0 |
| H2 | Allocation efficiency is a repeatable club trait **within** a season | split-half (odd vs even games) correlation of E across the 30 clubs, pooled over 4 seasons, > 0 with 95% CI excluding 0 |
| H3 | Allocation efficiency persists **from one season to the next** | year-to-year correlation of E across clubs (2023→24, 24→25, 25→26, pooled) > 0 with 95% CI excluding 0 |

Uncertainty: bootstrap over games (H1) and over clubs (H2, H3), 2,000 draws.

## Outputs fixed in advance
- Ranking of the 30 clubs by efficiency and wins lost, per season and pooled.
- **Where allocation fails** (descriptive): the LI distribution of each club's best two relievers (by q) vs its other relievers, and the share of their PAs in low leverage (LI < 0.85) and high leverage (LI ≥ 1.5).

## Known-answer checks before real data
- WE must rise with run lead and fall with outs. LI must be high in a tied ninth inning and near zero in a blowout.
- On a synthetic bullpen, E must be 1 for a perfect sort, about 0 for random assignment and negative for a reversed sort.
