# Ten seasons of Premier League data, and a tracker that updates itself

_Draft by Chin Guan Chung. The 10-season findings are final. The live-season section is as of gameweek 15 of
2026/27 and is to be finished when the season ends (the "To finish" notes say with what)._

## The project in one paragraph

I built a Premier League analytics project in Python in two parts. The first studies ten seasons (2015/16 to
2024/25) to answer five questions: the best club, the best players, the best XI and FPL squad, next season's
FPL prices, and how predictable matches are. It then checks every forecast against 2025/26, a season none of
the models saw. The second follows the season in progress. Twice a week a GitHub Actions workflow downloads the
latest results and FPL data, retrains the models, simulates the rest of the season 10,000 times and publishes a
dashboard, with no laptop needed.

## What ten seasons say

* **Man City are the best club of the decade.** They won 6 titles in 10 seasons, finished top four every time
  and collected 853 points, 52 more than anyone else. They rank first under every weighting tried.
* **Mohamed Salah is the standout player:** 2,085 FPL points, 43% more than Harry Kane, and the best rate of any
  player with 10,000+ minutes (7.80 points per 90).
* **Home advantage is real, and crowds drive it.** With fans, home teams won 45.2% of matches; behind closed
  doors in 2020/21 they won 37.9%, and away wins outnumbered home wins for the only time in the decade.
* **Matches are about as predictable as the betting market.** The result model is right 54.5% of the time,
  against 53.9% for the bookmakers' favourite and 40.8% for "always the home team". Form alone gets 46.6%, adding
  Elo ratings 52.4%, adding odds 54.5%.
* **Next-season FPL points can be forecast, a little.** The model beats "same as last season" (MAE 28.5 against
  29.9), and its 80% ranges held 75% of actual totals. The honest message is the width of those ranges:
  injuries, transfers and rotation decide a lot.

## Did it hold up on an unseen season?

On 2025/26 the player model kept its edge (MAE 27.8 against 29.7), 77% of actual totals fell inside the 80%
ranges, and the predicted best XI scored 1,571 points, 73% of the hindsight-perfect XI and 242 more than an XI
picked on the previous season's points.

## The live tracker

* **Data:** football-data.co.uk results and odds, the official FPL API, with backups when a source is down (the
  workflow opens an issue when that happens).
* **Projected final table:** a Poisson goals model on form and Elo, with the Dixon-Coles adjustment for draws,
  simulated 10,000 times. Replayed on past seasons from the same stage, it beat "points per game so far × 38"
  in all nine tests.
* **Next gameweek:** result probabilities and predicted scores, adjusted for injuries and suspensions.
* **FPL:** captain picks, a £100m squad for the rest of the season, a personal weekly briefing, and a running
  check of how accurate the forecasts are.

**After gameweek 15 of 2026/27:** Arsenal led on 34 points and had a 90% chance of the title in the projection
(84 points expected, 80% range 77–91). The pre-season match model had called 46.0% of 150 results, level with
the bookmakers' favourite (46.7%).

> **To finish at the end of the season:** the final table against the projection made after gameweek 15 (and
> how the title and relegation odds moved, from `dashboard/projection_history.csv`); the model tracker's final
> accuracy against the bookmakers; the FPL forecast accuracy over the season (from
> `dashboard/fpl_forecast_history.csv`); and what I would change.

## What I learned

* **Baselines keep you honest.** Every model is compared with the simplest sensible alternative, and the gains
  are modest: football has a lot of noise.
* **Leakage is easy to miss.** Every feature uses only information from before kick-off; the tests check it.
* **Automation changes the project.** Once it runs on a schedule, missing data, a source changing format and
  games played mid-run all have to be handled, not just the happy path.

_Code and dashboards: github.com/Chin-Guan-Chung/premier-league-analytics_
