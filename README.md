# Premier League Analytics · 2015/16 to the live season

**Done by Chin Guan Chung**

[![Live season refresh](https://github.com/Chin-Guan-Chung/premier-league-analytics/actions/workflows/live-season.yml/badge.svg)](https://github.com/Chin-Guan-Chung/premier-league-analytics/actions/workflows/live-season.yml)
[![Tests](https://github.com/Chin-Guan-Chung/premier-league-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/Chin-Guan-Chung/premier-league-analytics/actions/workflows/tests.yml)

A data-science project on the Premier League in two parts:

1. **A 10-season study (2015/16 – 2024/25)** that answers five questions with pandas, seaborn, Plotly and
   scikit-learn, then checks every forecast against the 2025/26 season that none of the models saw.
2. **A live season tracker** that follows the season in progress and **updates itself twice a week**: the live
   table, a projected final table, predictions for the next gameweek, how the models are doing, and FPL picks.
   Latest results as text: [`dashboard/live_summary.md`](dashboard/live_summary.md).

**Interactive dashboards:** [Live season tracker](https://chin-guan-chung.github.io/premier-league-analytics/live.html) · [10-season study (2015/16 – 2024/25)](https://chin-guan-chung.github.io/premier-league-analytics/index.html)

| Live tracker: projected final table | Live tracker: next gameweek | 10-season study: predicted players |
|:-:|:-:|:-:|
| ![Projected final table](docs/images/live-final-table.png) | ![Next gameweek predictions](docs/images/live-next-gameweek.png) | ![Top projected players with 80% ranges](docs/images/index-xi-fpl-squad.png) |

_Screenshots from December 2026 (after gameweek 15). A write-up of the project: [`docs/season_writeup.md`](docs/season_writeup.md)._

### Part 1: the five questions

| # | Question | How it is answered |
|:-:|---|---|
| Q1 | Which is the best club? | A weighted 10-season **Club Score**, with a check of whether the winner changes under other weightings |
| Q2 | Who are the best players? | Career **FPL points** and an **Attacking Score** from goals, xG, assists and xA per 90 minutes |
| Q3 | What is the best starting XI? | A gradient-boosting model predicts next-season FPL points **with 80% ranges**; optimisers pick the best XI and a **£100m FPL-legal squad** with a weekly captain plan |
| Q4 | What will FPL prices be next season? | A random forest projects end-of-season FPL prices |
| Q5 | How much does home advantage matter, and how predictable are matches? | Season trends, a **result classifier with a calibration check**, and a Poisson goals model, using form, Elo ratings and betting odds |

Every model is compared with a simple baseline, and all the results and "Key takeaways" are **computed in the
notebook**, so no number in the write-up is typed by hand. See §8 of the notebook for the final answers and
§7 for the 2025/26 reality check.

## Project layout

```
premier_league_analytics_2016_2025.ipynb   The analysis: story, charts and results (run top to bottom)
premier_league_live_season.ipynb           Live tracker for the season in progress (re-run twice a week)
pl_analytics/                              Reusable code imported by both notebooks
    theme.py        Premier League colours, Plotly template, Matplotlib style, tables, result cards
    data.py         Cached downloads and loaders (matches, FPL, Gameweek-1 squads, Understat)
    features.py     League tables, Club Score, match features (form, Elo, odds), player history
    models.py       ML pipelines, XI and FPL-squad optimisers, captain plan, calibration
    live.py         Live season: refreshed loaders with fallbacks, upcoming-fixture features, FPL projections
    fpl_team.py     Personal FPL assistant: your team, free transfers, transfer plan, line-up and briefing
    simulation.py   Final-table projection: Monte Carlo season with the Poisson goals model, and its backtest
    charts.py       Pitch chart shared by the notebook and the dashboard
    dashboard.py    Stand-alone HTML dashboard export
    archive.py      Gameweek picker: a saved copy of the live page after every gameweek
tests/                                     pytest checks (official tables, no leakage, FPL rules, live loaders)
scripts/run_notebook.py                    Runs a notebook headlessly (used by the scheduled workflow)
scripts/build_live_notebook.py             Builds the live notebook from plain-text cells (edit this, then rebuild)
.github/workflows/live-season.yml          Twice-weekly refresh of the live dashboard
.github/workflows/tests.yml                Tests on every pull request and push to main
.github/workflows/release.yml              Manual release: version, changelog and GitHub release from commit messages
scripts/release_notes.py                   Next version and release notes from "type: summary" commits
docs/                                      Write-up and README screenshots
dashboard/index.html                       10-season interactive charts (written by the analysis notebook)
dashboard/live.html, live_summary.md       Live season page and a Markdown summary (written by the live notebook)
dashboard/projection_history.csv           Final-table projection after every gameweek, for the trend charts
dashboard/archive/<season>/                The live page as it was after each gameweek, for the gameweek picker
dashboard/fpl_forecast_history.csv         Each gameweek's FPL forecasts and, once played, the actual points
config/points_deductions.csv               Points deductions applied to the live table and the projection
data_cache/                                Downloaded CSVs (created on first run)
```

## How to run

Requires Python 3.10 or newer (tested on 3.13 and 3.14; the scheduled workflow uses 3.13).

```bash
pip install -r requirements.txt
```

Then open `premier_league_analytics_2016_2025.ipynb` in Jupyter, VS Code or JupyterLab and run all cells. The first
run downloads about 40 public CSV files into `data_cache/`; later runs work offline. A full run takes about two minutes.

The live tracker, `premier_league_live_season.ipynb`, runs the same way (about a minute), or headlessly:

```bash
python scripts/run_notebook.py premier_league_live_season.ipynb
```

To run the tests (the table tests use the cached data, so run the notebook once first):

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest
```

## The dashboards

Both are published with GitHub Pages after every refresh:
**[live season tracker](https://chin-guan-chung.github.io/premier-league-analytics/live.html)** and **[10-season study](https://chin-guan-chung.github.io/premier-league-analytics/index.html)**.

* **`dashboard/index.html`** (written by the 10-season notebook): club trends, league tables, player leaderboards,
  the predicted XI and FPL squad, price movers, match calibration and the 2025/26 reality check.
* **`dashboard/live.html`** (written by the live notebook, refreshed twice a week): the live table, the projected
  final table, next-gameweek predictions, the model tracker and FPL picks. Sized for a phone screen.

The two pages link to each other. Open them from the links above, or open the files in any browser; no Python is
needed. Plotly.js loads from the jsDelivr CDN, so the pages need an internet connection. If a page looks out of
date, reload it with Ctrl + Shift + R: the date at the top says when it was last updated.

## Live season tracker

`premier_league_live_season.ipynb` follows the season in progress (it works out which season from today's date;
set `PL_LIVE_SEASON=2026-27` to choose one). Each run:

* downloads the newest results and FPL data and **retrains the match models on every result so far**;
* shows the live table, the title race and Elo ratings; a **projected final table**; result probabilities and
  predicted scores for the next gameweek; how the pre-season model is doing against the bookmakers; FPL leaders, value, goals vs xG, price
  changes, captain picks and a £100m squad for the rest of the season;
* writes `dashboard/live.html` and `dashboard/live_summary.md` (readable on GitHub, including the mobile app).

Next gameweek's predicted scores allow for injuries and suspensions: each club's available attack (its main
midfielders and forwards, weighted by xG + xA) and defence (goalkeepers and defenders, weighted by minutes),
from FPL's injury news. The FPL tab also tracks the forecasts: each gameweek's top 200 are saved before it starts
and scored against the actual points afterwards, next to the "points per game so far" baseline.

**Gameweek picker:** the drop-down at the top of the live page switches between the latest version and the page
as it was after any earlier gameweek, so you can look back at what the tracker predicted at the time. Each
refresh between gameweeks saves a copy in `dashboard/archive/<season>/` (the latest run for a gameweek wins);
runs during a gameweek do not, so a copy never holds a half-played week.

A game counts as played from the final whistle. A run in the middle of a gameweek shows the results so far and
predicts that gameweek's remaining games. Captain picks are outfield players only.

To change the notebook, edit `scripts/build_live_notebook.py` and rebuild it with
`python scripts/build_live_notebook.py premier_league_live_season.ipynb`.

Every loader uses the freshest source it can reach and records which one it used, shown at the top of the page:

| Data | First choice | Fallback |
|---|---|---|
| Results this season | football-data.co.uk (with odds), topped up with newer FPL scores | FPL fixture list (scores only) |
| Results, past seasons | football-data.co.uk | FPL fixture lists from 2019/20 (scores only) |
| FPL players and fixtures | Official FPL API (`fantasy.premierleague.com/api`) | vaastav/Fantasy-Premier-League (a few weeks behind) |
| Odds for the next gameweek | football-data.co.uk `fixtures.csv` | A form + Elo model without odds |

### Projected final table

The rest of the season is simulated 10,000 times. The goals model (form + Elo, refitted on every result so far)
gives each remaining fixture an expected number of home and away goals, with every club's form and rating held at
today's level; scores are drawn with the Dixon-Coles adjustment (more 0-0 and 1-1 draws than independent
Poisson goals, with the strength fitted to past results) and added to the real results. The page shows expected points, the chance
of the title, the top four and relegation, the chance of each finishing position, and how those odds have moved
(each run is saved in `dashboard/projection_history.csv`).

It is checked against the last three finished seasons, projected from the same stage of the season with only
the data available then. In development (from match 100, 190 and 280 of 2023/24, 2024/25 and 2025/26) its final
points were closer than "points per game so far × 38" in all nine cases. Injuries count for next gameweek
only; transfers and managerial changes are not foreseen.

**Points deductions:** add a row to `config/points_deductions.csv` (season, club, points, reason). It can be
edited on github.com, in the phone browser too, and the next refresh takes it off the table and the projection.

### Your FPL team (weekly briefing)

Give the tracker your FPL team ID and every refresh between gameweeks posts a briefing: suggested transfers
(judged on the next five gameweeks; free transfers when they gain more than half a point, at most one
four-point hit, only if it gains more than 4.5), then captain, vice-captain, starting XI and bench order. It also
appears as a "My team" tab on the live page and in `live_summary.md`.

Set it up once, in a phone browser:

1. Find your team ID: on fantasy.premierleague.com open **Points**; the address reads `.../entry/<ID>/event/...`.
2. On github.com: **Settings → Secrets and variables → Actions → Variables → New repository variable**,
   name `FPL_TEAM_ID`, value your ID.
3. The next refresh opens an issue called **Weekly FPL briefing** and adds each week's briefing as a comment,
   so the GitHub app notifies you. This repository is public, so the briefing (your team name and players) is
   public too, as your team already is on the FPL site.

Optional Telegram message: create a bot with @BotFather, then add the secrets `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_CHAT_ID` (**Settings → Secrets and variables → Actions → Secrets**).

Limits: the public FPL API shows your team as of the last deadline (not transfers made since) and not what you
paid for each player, so selling prices are taken as today's prices. Runs during a gameweek skip the briefing.

### Automation

`.github/workflows/live-season.yml` runs every **Tuesday and Friday at 06:17 UTC**, after the weekend and the
midweek games, or on demand from the Actions tab (including the GitHub mobile app). It executes the live
notebook, then runs the tests (so the league-table tests use the fresh downloads), commits the refreshed
`dashboard/live.html`, `live_summary.md` and `projection_history.csv` to the default branch, and keeps the
executed notebook as a downloadable artifact for 30 days.

If a main source could not be reached and a backup was used, the workflow opens an issue titled "Live season
refresh used backup data" (or comments on the open one), so GitHub notifies you, including in the mobile app.
It closes the issue once every main source is back.

`.github/workflows/tests.yml` runs the tests on every pull request and on pushes to `main`.

After each refresh the workflow republishes the `dashboard` folder with GitHub Pages (the links at the top of this
README). Pages is switched on in **Settings → Pages → Source: GitHub Actions**, with the repository variable
`DEPLOY_PAGES` set to `true`; delete the variable to stop publishing.

## Data sources

| Data | Source |
|---|---|
| Match results, stats and betting odds | [football-data.co.uk](https://www.football-data.co.uk/englandm.php) |
| Fantasy Premier League player data, Gameweek-1 squads | [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) |
| Understat goals, xG, assists and xA | [understat_players_aggregated](https://github.com/vibedatascience/understat_players_aggregated) |
| Live FPL players, prices, xG/xA and fixtures | [Official FPL API](https://fantasy.premierleague.com/api/bootstrap-static/) (unofficial, no key) |

The datasets are community-maintained; check each source's terms before redistributing the data.

## Method notes and limitations

* Every model is tested on **later seasons than it was trained on**, and every feature uses only information from
  before the thing being predicted (tests in `tests/test_features.py` check this for the match features).
* League tables are rebuilt from results, so points deductions (Everton and Nottingham Forest in 2023/24) are not
  applied; `tests/test_tables.py` documents this.
* "FPL price" is the Fantasy Premier League game price, not a transfer fee. FPL points are a game metric, not a
  complete measure of football ability.
* Player forecasts are transfer-aware up to Gameweek 1. Later moves, loans and injuries are not visible to them.
* This is an educational analysis, not betting advice.

## Releases

Releases are made by hand from the GitHub app: **Actions → Release → Run workflow**. It reads the commit
messages since the last release, picks the next version (a breaking change bumps the major number, a `feat`
the minor, anything else the patch; or choose the bump), adds a section to `CHANGELOG.md`, tags the commit and
publishes a GitHub release with the notes. The automatic dashboard refreshes are left out of the notes.

## Contributing

* Branches are named by type: `feat/<feature>`, `fix/<bug>`, `docs/<topic>`, `ci/<change>`, `refactor/<area>`.
* Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
  `type: summary`, with no scope in brackets, e.g. `feat: add captain picks` or `fix: escape regex backslashes`.
  Types used here: `feat`, `fix`, `docs`, `test`, `refactor`, `build`, `ci`, `chore`.
* Run `python -m pytest` before pushing.
