# Do managers use their best relievers in the biggest moments?

**Headline: across 2023–2026, MLB clubs captured only about a quarter (25%) of the value they could get by putting their best relievers in the highest-leverage spots. Their two best relievers faced 42% of the batters in a 9th inning with a 3–4 run lead (average leverage 0.51) but only 23% of the batters in tight 6th–8th inning spots, which carry five times the leverage (2.54). How well a club allocates is stable within a season but does not carry over to the next one.**

![Bullpen leverage](figures/bullpen_leverage.png)

**Decision question:** how well does each club match reliever quality to game leverage, how many wins does a poor match cost, and is good allocation a repeatable skill of an organization?

| Test (2023–2026, 120 club-seasons) | Result |
|:--|:--|
| H1 · Clubs allocate better than random | Mean efficiency **25%** (95% CI 24–25%) `CONFIRMED` |
| H2 · Efficiency is stable within a season (odd vs even games) | r = **0.72** (95% CI 0.64–0.80); about 0.84 for a full season `CONFIRMED` |
| H3 · Efficiency carries over to the next season | r = 0.13 (95% CI −0.08 to 0.31) `NOT CONFIRMED` |
| Wins gained vs random assignment | 0.8 per club-season, on average |
| Wins left vs a perfect sort (ceiling) | 2.3 per club-season, on average |

Efficiency: 0% = relievers used at random, 100% = the best arms always in the biggest spots (same pitchers, same number of batters each).

## Findings

1. **The save rule is the clearest leak (descriptive, pre-registered output).**

   | Situation | Average leverage | Batters faced by the club's two best relievers |
   |:--|--:|--:|
   | Tight spots, 6th–8th inning (LI 1.5+) | 2.54 | **23%** |
   | 9th inning or later, lead of 1–2 | 2.84 | 45% |
   | 9th inning or later, lead of 3–4 | 0.51 | **42%** |
   | Blowouts (lead of 5+ or down 4+) | 0.12 | 8% |

   Across the season, 45% of the batters the two best relievers faced came in low leverage (LI below 0.85), and 14% came in blowouts. `INTERPRETATION`: protecting a 3–4 run lead in the 9th with the closer, instead of using him in a tied 7th or 8th, is where most of the value goes.

2. **Clubs do better than random, but not by much (`CONFIRMED`).** Mean efficiency is 25%: clubs gain about 0.8 wins a season over random use and leave about 2.3 wins on the table against a perfect sort. The perfect sort is a ceiling, because real bullpens face fatigue, availability and platoon limits. Using each reliever's previous-season quality (what a club could know in advance), efficiency is 21%.

3. **Allocation is a within-season trait, not an organizational skill (H2 `CONFIRMED`, H3 `NOT CONFIRMED`).** A club's efficiency in odd games predicts its efficiency in even games well (r = 0.72), but this season's efficiency barely predicts next season's (r = 0.13).
   - `INTERPRETATION`: allocation depends on who is in the bullpen and what roles they hold that year, more than on a stable club philosophy.
   - That makes it fixable during a season. A club that sits low by midseason is likely to stay low unless it changes how it uses its relievers.

4. **Club ranking (pooled 2023–2026).**
   - Highest: Seattle (33%), Miami (33%), San Diego (32%), Boston (32%).
   - Lowest: Detroit (12%), Kansas City (14%), the Cubs (16%), and the White Sox, Baltimore and Washington (18% each).
   - Single seasons ranged from −8% (St. Louis 2026, worse than random) to 51% (Seattle 2023).
   - Because rankings do not carry over between seasons (finding 3), read the pooled ranking as a four-year record, not as a fixed trait.
   - Full tables: `output/ranking_pooled.csv` and `output/team_seasons.csv`.

## How leverage was measured

- **Win expectancy:** a gradient-boosted model of the batting team's chance to win. It uses inning, half, outs, runners and run difference, fit on the same 9,718 games.
  - On a held-out season (2026), its Brier score is 0.158 (a coin flip scores 0.25), and its predictions are within 1 point of the observed win rates in every bin.
- **Leverage index (LI):** the average swing in win expectancy over a plate appearance from that state, divided by the league average.
- **Sanity checks against known values:**
  - Bottom of the 9th, tied, nobody on, 0 outs: LI 1.88.
  - Bottom of the 9th, down 1, bases loaded, 2 outs: LI 10.9.
  - Top of the 9th with a 3-run lead, nobody on: LI 0.42.
  - A 7-run game in the 6th: LI 0.21.

  These are close to the values in published leverage tables.

## Method

- **Data:** MLB Stats API play-by-play, every regular-season game 2023–2026: 9,718 games and 735,121 plate appearances (`src/pull_pbp.py`). The game state at the start of each plate appearance is rebuilt from the previous one, including the automatic runner in extra innings. Reliever quality comes from Baseball Savant season leaderboards (`src/pull_quality.py`).
- **Reliever:** any pitcher after his team's first pitcher of the game.
- **Quality:** xwOBA allowed, regressed toward league average with 200 batters faced and converted to runs per batter. It is available for 99.3% of reliever plate appearances.
- **Efficiency per club-season:** compares the actual sum of leverage × quality with random use and with the perfect sort (`src/bullpen.py`).
- **Pre-registration:** `PREREGISTRATION.md` was committed before the data was downloaded; the git history shows the order.
- **Known-answer tests** (`tests/`, 4):
  - A perfect sort gives 100%, random use about 0%, and a reversed sort is clearly negative.
  - Game-state tracking works through a double play and an extra-inning automatic runner.
  - A walk-off moves win expectancy to 1.

```bash
pip install -r requirements.txt
python src/pull_pbp.py && python src/pull_quality.py
cd src && python run.py && python context.py && python figure.py
python -m pytest tests -q
```

## Limitations
- **The perfect sort ignores real constraints:** rest days, warm-ups, matchups, injuries and the fact that leverage is only known as the game unfolds. Read "wins left" as a ceiling.
- **Quality is measured after the fact** (same-season xwOBA). The previous-season version gives a similar picture (21%).
- **"Best two relievers"** is defined by that season's quality. Some earned their role during the season, so part of their early low-leverage use is expected.
- **Leverage comes from a model fit on these same games.** Its values match published tables, but small differences are possible.
- **Wins** use about 10 runs per win at average leverage.

---

# ¿Los managers usan a sus mejores relevistas en los momentos más importantes? (ES)

**Titular: entre 2023 y 2026, los equipos de MLB capturaron solo cerca de una cuarta parte (25%) del valor que podrían obtener poniendo a sus mejores relevistas en los momentos de más presión. Sus dos mejores relevistas enfrentaron el 42% de los bateadores en una novena entrada con ventaja de 3–4 carreras (presión promedio 0.51), pero solo el 23% en momentos apretados de la sexta a la octava, que tienen cinco veces más presión (2.54). Qué tan bien reparte un equipo su bullpen es estable dentro de una temporada, pero no se repite a la siguiente.**

## Hallazgos
1. **La regla del salvamento es la fuga más clara.**
   - Los dos mejores relevistas de cada equipo lanzan más en una novena con ventaja de 3–4 carreras (42%) que en momentos apretados de la sexta a la octava (23%).
   - El 45% de sus bateadores llegó en momentos de poca presión.
2. **Los equipos lo hacen mejor que al azar, pero no por mucho (`CONFIRMED`).**
   - Ganan cerca de 0.8 victorias por temporada frente a un uso al azar.
   - Dejan cerca de 2.3 frente a un orden perfecto, que es un techo teórico.
3. **Es algo de cada temporada, no una habilidad fija de la organización.**
   - Dentro de la temporada se repite (r = 0.72, `CONFIRMED`).
   - De un año al otro no se repite (r = 0.13, `NOT CONFIRMED`).
   - Eso quiere decir que se puede corregir durante la temporada.
4. **Ranking 2023–2026:**
   - Arriba: Seattle, Miami, San Diego y Boston.
   - Abajo: Detroit, Kansas City y los Cubs.

## Limitaciones
- El orden perfecto ignora el descanso, el calentamiento, los enfrentamientos y las lesiones.
- La calidad se mide con la misma temporada. Con la temporada anterior, la eficiencia da 21%.
- El leverage sale de un modelo ajustado con estos mismos partidos.

---
*Emerson Jimenez · Emerson Performance · https://ejimenezperformance.github.io*
