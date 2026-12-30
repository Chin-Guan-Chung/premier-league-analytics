"""Build premier_league_live_season.ipynb from the cells below (kept as plain strings, so diffs stay readable).

Usage: python scripts/build_live_notebook.py premier_league_live_season.ipynb
The notebook is saved without outputs; run it with scripts/run_notebook.py.
"""
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(new_code_cell(s.strip("\n")))

md("""
# Premier League live season tracker

**Done by Chin Guan Chung**

The companion to `premier_league_analytics_2016_2025.ipynb`. That notebook studies ten finished seasons; this one
follows **the season in progress** and is re-run automatically twice a week by GitHub Actions
(`.github/workflows/live-season.yml`), after the weekend and the midweek games.

Each run downloads the newest results and FPL data, **retrains the models on every match played so far**, and writes
`dashboard/live.html`, `dashboard/live_summary.md` and `dashboard/projection_history.csv`. Every number below is computed, so nothing goes stale.

| § | What it shows | Changes every run? |
|:-:|---|---|
| 1 | Live league table, title race, club Elo ratings | Yes |
| 2 | Next gameweek: result probabilities and predicted scores | Yes |
| 3 | Projected final table: 10,000 simulated seasons, title / top-four / relegation odds, and their trend | Yes |
| 4 | How well the pre-season match model is doing this season | Yes |
| 5 | FPL: leaders, value, goals vs xG, pre-season forecast vs reality, price changes | Yes |
| 6 | FPL: captain picks for next gameweek and a £100m squad for the rest of the season | Yes |
| 7 | Dashboard and summary export | Yes |

**Data and fallbacks.** Each loader uses the freshest source it can reach and says which it used (§0.2):
results and odds from football-data.co.uk (topped up with newer scores from the FPL fixture list), and FPL players
and fixtures from the official FPL API (falling back to the vaastav/Fantasy-Premier-League mirror, which runs a few
weeks behind). This is an educational analysis, not betting advice.
""")

md("# 0 · Setup")
code('''
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from IPython.display import Markdown, display
from sklearn.metrics import accuracy_score, log_loss

from pl_analytics.theme import *          # PL colours, Plotly template, table and tile helpers
from pl_analytics.data import *           # history loaders
from pl_analytics.features import *       # league tables, match and player features
from pl_analytics.models import *         # pipelines, FPL-squad optimiser, calibration
from pl_analytics.live import *           # live-season loaders, upcoming-fixture features, FPL projections
from pl_analytics.simulation import *     # final-table projection (Monte Carlo season)
from pl_analytics.fpl_team import *       # personal FPL assistant (needs FPL_TEAM_ID)
from pl_analytics.charts import draw_xi_pitch
from pl_analytics.dashboard import write_dashboard
from pl_analytics.archive import archive_live_page

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Skipping features without any observed values")

LIVE_SEASON = os.environ.get("PL_LIVE_SEASON") or current_season_label()     # e.g. "2026-27"
LIVE_YEAR = int(LIVE_SEASON[:4])
HISTORY_SEASONS = seasons_between("2015-16", season_label(LIVE_YEAR - 1))     # finished seasons for training
FPL_HISTORY = seasons_between("2016-17", season_label(LIVE_YEAR - 1))
RUN_TIME = datetime.now(timezone.utc)
SOURCES = {}                                                                  # which source each loader used
LIVE_LABEL = LIVE_SEASON.replace("-", "/")
print(f"Live season {LIVE_LABEL} · history {HISTORY_SEASONS[0]} → {HISTORY_SEASONS[-1]} · run {RUN_TIME:%Y-%m-%d %H:%M} UTC")
''')

md("### 0.2 · Load the live season and the history")
code('''
fpl_live = load_fpl_live(LIVE_SEASON)
SOURCES["FPL players and fixtures"] = fpl_live["source"]
finished_gw, next_gw = fpl_live["finished_gw"], fpl_live["next_gw"]
fixtures_live = fpl_live["fixtures"]

matches_live, SOURCES[f"Results {LIVE_LABEL}"] = load_live_matches(LIVE_SEASON, fixtures_live)
matches_hist, SOURCES["Results, past seasons"] = load_history_matches(HISTORY_SEASONS, load_matches)
SEASON_STARTED = len(matches_live) > 0
PROGRESS = progress_label(fixtures_live, finished_gw, next_gw)   # e.g. "gameweek 15 and 4 of 10 games of gameweek 16"

stat_tiles([
    ("Season", LIVE_LABEL),
    ("Gameweeks completed", finished_gw),
    ("Next gameweek", next_gw or "—"),
    ("Matches played", len(matches_live)),
    ("FPL players", f"{len(fpl_live['players']):,}"),
])
display(pl_table(pd.DataFrame(SOURCES.items(), columns=["Data", "Source used this run"]), highlight_first=False))
''')

md("""
# 1 · The table

### 1.1 · Live league table
Rebuilt from the results (points, goal difference, goals scored). Points deductions listed in
`config/points_deductions.csv` are taken off.
""")
code('''
fig_table = fig_race = fig_elo = None
table_live = league_table(matches_live) if SEASON_STARTED else pd.DataFrame()
DEDUCTIONS = load_points_deductions(LIVE_SEASON)
if SEASON_STARTED and DEDUCTIONS:
    table_live = apply_deductions(table_live, DEDUCTIONS)
print("Points deductions:", ", ".join(f"{c} −{p}" for c, p in DEDUCTIONS.items()) or "none")
standings_hist = build_season_standings(matches_hist)
prev_ppm = standings_hist[standings_hist["season"] == HISTORY_SEASONS[-1]].set_index("team")["Points_per_match"].to_dict()


def recent_form(team, n=5):
    """Last n results for a club, oldest first, as W / D / L."""
    games = matches_live[(matches_live["HomeTeam"] == team) | (matches_live["AwayTeam"] == team)].sort_values("match_date")
    letters = []
    for r in games.tail(n).itertuples():
        won = "H" if r.HomeTeam == team else "A"
        letters.append("D" if r.FTR == "D" else ("W" if r.FTR == won else "L"))
    return "".join(letters)


if SEASON_STARTED:
    table_live["Form"] = table_live["team"].map(recent_form)
    n_clubs = len(table_live)
    zone = np.where(table_live["Position"] <= 4, "#E0FDFF",
                    np.where(table_live["Position"] > n_clubs - 3, "#FFE3EC", "white"))
    columns = ["Position", "team", "MP", "W", "D", "L", "GD", "Points", "Form"]          # narrow enough for a phone
    fig_table = go.Figure(go.Table(
        columnwidth=[24, 100, 26, 24, 24, 24, 32, 32, 72],
        header=dict(values=[f"<b>{c}</b>" for c in ["#", "Club", "P", "W", "D", "L", "GD", "Pts", "Form"]],
                    fill_color=PL["purple"], font=dict(color="white", size=13), align="left", height=30),
        cells=dict(values=[table_live[c] for c in columns], fill_color=[zone] * len(columns),
                   font=dict(color=PL["purple"], size=13), align="left", height=28),
    ))
    fig_table.update_layout(title=pl_title(f"Table after GW {finished_gw}",
                                           "Cyan = top four · pink = bottom three · form = last 5, newest right"),
                            height=130 + 29 * n_clubs, margin=dict(l=10, r=10, t=90, b=10))
    fig_table.show()
''')

md("### 1.2 · The title race")
code('''
if SEASON_STARTED:
    long = pd.concat([team_rows(matches_live, "home"), team_rows(matches_live, "away")])
    long = long.merge(matches_live[["match_id", "match_date"]], on="match_id").sort_values("match_date")
    long["match_no"] = long.groupby("team").cumcount() + 1
    long["cum_points"] = long.groupby("team")["points"].cumsum()
    leaders = table_live["team"].head(6).tolist()
    fig_race = go.Figure()
    for team in table_live["team"][::-1]:                                   # leaders drawn last, on top
        d = long[long["team"] == team]
        lead = team in leaders
        fig_race.add_trace(go.Scatter(
            x=d["match_no"], y=d["cum_points"], mode="lines+markers" if lead else "lines", name=team,
            showlegend=lead, line=dict(color=club_color(team) if lead else PL["grid"], width=3 if lead else 1.5),
            hovertemplate=f"<b>{team}</b><br>Match %{{x}} · %{{y}} pts<extra></extra>"))
    fig_race.update_layout(title=pl_title("The race: points by match",
                                          "Top six in colour, everyone else in grey"),
                           xaxis_title="Matches played", yaxis_title="Points", height=520)
    fig_race.show()
''')

md("""
### 1.3 · Club strength now: Elo ratings
The same Elo system as the 10-season notebook, run through every match up to the latest result.
""")
code('''
history = finalise_matches(pd.concat([matches_hist, matches_live], ignore_index=True))
all_features, elo_now = build_match_features(history)
live_clubs = sorted(set(fixtures_live["HomeTeam"]) | set(fixtures_live["AwayTeam"]))
elo_table = (pd.DataFrame({"team": live_clubs, "elo": [elo_now.get(t, np.nan) for t in live_clubs]})
             .dropna().sort_values("elo", ascending=True))
fig_elo = go.Figure(go.Bar(x=elo_table["elo"], y=elo_table["team"], orientation="h",
                           marker_color=[club_color(t) for t in elo_table["team"]],
                           text=elo_table["elo"].round(0).astype(int), textposition="outside", cliponaxis=False,
                           hovertemplate="<b>%{y}</b><br>Elo %{x:.0f}<extra></extra>"))
fig_elo.update_layout(title=pl_title("Club strength: Elo now",
                                     "1500 = average · bigger wins move ratings more"),
                      xaxis=dict(range=[elo_table["elo"].min() - 60, elo_table["elo"].max() + 40], title="Elo"),
                      yaxis=dict(showgrid=False), height=640)
fig_elo.show()
''')

md("""
# 2 · Next gameweek

### 2.1 · Match models, retrained on every result so far
The model type is chosen exactly as in the 10-season notebook: candidates are compared on the last finished season
by log loss. The chosen model is then refitted on **every match played, including this season's**, so each run
learns from the latest results. Betting odds are used when they exist for both the history and the upcoming
fixture; otherwise a form + Elo model makes that prediction.
""")
code('''
OUTCOMES = ["H", "D", "A"]
NO_ODDS_FEATURES = FORM_FEATURES + ELO_FEATURES
hist_feat = all_features[all_features["season"] != LIVE_SEASON]
live_feat = all_features[all_features["season"] == LIVE_SEASON]
USE_ODDS = hist_feat["p_home"].notna().mean() > 0.5
selection_features = match_feature_cols if USE_ODDS else NO_ODDS_FEATURES

val_year = hist_feat["season_start_year"].max()
sel_train = hist_feat[hist_feat["season_start_year"] < val_year]
sel_val = hist_feat[hist_feat["season_start_year"] == val_year]
outcome_candidates = candidate_outcome_models()
selection = []
for name, make in outcome_candidates.items():
    m = make().fit(sel_train[selection_features], sel_train["FTR"])
    selection.append({"Model": name,
                      "Validation accuracy": accuracy_score(sel_val["FTR"], m.predict(sel_val[selection_features])),
                      "Validation log loss": log_loss(sel_val["FTR"], m.predict_proba(sel_val[selection_features]),
                                                      labels=m.classes_)})
selection = pd.DataFrame(selection).sort_values("Validation log loss").reset_index(drop=True)
best_outcome_name = selection.loc[0, "Model"]
print(f"Chosen on {season_label(val_year)}: {best_outcome_name} · odds features {'used' if USE_ODDS else 'not available'}")
display(pl_table(selection, precision=3))

played_feat = all_features                                     # every played match, this season included
outcome_now = {cols: outcome_candidates[best_outcome_name]().fit(played_feat[list(cols)], played_feat["FTR"])
               for cols in {tuple(selection_features), tuple(NO_ODDS_FEATURES)}}
goals_now = {cols: make_goal_model().fit(played_feat[list(cols)], played_feat[["FTHG", "FTAG"]])
             for cols in outcome_now}

# Dixon-Coles: independent Poisson goals give too few 0-0 and 1-1 draws; rho < 0 corrects that
RHO = fit_goal_model_rho(goals_now[tuple(NO_ODDS_FEATURES)], played_feat, NO_ODDS_FEATURES)
draws_actual = (played_feat["FTR"] == "D").mean()
rates_fit = np.clip(goals_now[tuple(NO_ODDS_FEATURES)].predict(played_feat[NO_ODDS_FEATURES]), 0.05, None)
draws_poisson = outcome_probabilities(rates_fit[:, 0], rates_fit[:, 1])[1].mean()
draws_dc = outcome_probabilities(rates_fit[:, 0], rates_fit[:, 1], RHO)[1].mean()
print(f"Draws: actual {draws_actual:.1%} · plain Poisson {draws_poisson:.1%} · Dixon-Coles (rho {RHO:.3f}) {draws_dc:.1%}")

# Injuries and suspensions: how much of each club's usual attack and defence can play next gameweek
CLUB_AVAIL = club_availability(fpl_live["players"])
weakened = CLUB_AVAIL[(CLUB_AVAIL < 0.9).any(axis=1)].sort_values("attack")
if len(weakened):
    display(pl_table(weakened.rename(columns={"attack": "Attack available", "defence": "Defence available"})
                     .rename_axis("Club").reset_index(), precision=2, highlight_first=False))
''')

md("### 2.2 · Predictions for the next gameweek")
code('''
fig_next = None
next_predictions = pd.DataFrame()
if next_gw:
    nxt = upcoming_fixtures(fixtures_live, next_gw)   # a run mid-gameweek predicts only the games still to play
    upcoming = nxt.assign(match_date=nxt["kickoff"].dt.tz_convert(None).dt.normalize(), season=LIVE_SEASON,
                          season_start_year=LIVE_YEAR)[["HomeTeam", "AwayTeam", "match_date", "season", "season_start_year"]]
    upcoming_odds = load_upcoming_odds()
    SOURCES["Upcoming odds"] = "football-data.co.uk" if len(upcoming_odds) else "not available"
    upcoming = attach_odds(upcoming, upcoming_odds)
    up_feat = upcoming_match_features(history, upcoming)

    rows = []
    for _, match in up_feat.iterrows():
        cols = tuple(selection_features) if (USE_ODDS and pd.notna(match["p_home"])) else tuple(NO_ODDS_FEATURES)
        X = match[list(cols)].to_frame().T.astype(float)
        proba = dict(zip(outcome_now[cols].classes_, outcome_now[cols].predict_proba(X)[0]))
        home_goals, away_goals = adjust_goal_rates(pd.DataFrame([match]), goals_now[cols].predict(X), CLUB_AVAIL)[0]
        rows.append({"Home": match["HomeTeam"], "Away": match["AwayTeam"], "Kick-off": match["match_date"].date(),
                     "Home win": proba["H"], "Draw": proba["D"], "Away win": proba["A"],
                     "Predicted score": f"{home_goals:.1f} – {away_goals:.1f}",
                     "Odds used": "yes" if len(cols) > len(NO_ODDS_FEATURES) else "no"})
    next_predictions = pd.DataFrame(rows)
    next_predictions["Pick"] = next_predictions[["Home win", "Draw", "Away win"]].idxmax(axis=1)
    display(pl_table(next_predictions, precision=2, highlight_first=False))

    labels = ("<b>" + next_predictions["Home"] + "</b> v " + next_predictions["Away"] + "<br>"
              + next_predictions["Predicted score"]).tolist()[::-1]                 # score under the fixture
    fig_next = go.Figure()
    for outcome, color in [("Home win", PL["purple"]), ("Draw", PL["grey"]), ("Away win", PL["pink"])]:
        values = next_predictions[outcome].tolist()[::-1]
        fig_next.add_trace(go.Bar(x=values, y=labels, orientation="h", name=outcome, marker_color=color,
                                  text=[f"{v:.0%}" for v in values], textposition="inside", insidetextanchor="middle",
                                  hovertemplate="%{y}<br>" + outcome + " %{x:.0%}<extra></extra>"))
    fig_next.update_layout(barmode="stack", title=pl_title(f"GW {next_gw}: result chances",
                                                           "Home win / draw / away win · predicted score under each fixture"),
                           xaxis=dict(tickformat=".0%", range=[0, 1], showgrid=False), yaxis=dict(showgrid=False),
                           legend=dict(y=-0.04, yanchor="top", traceorder="normal"), height=170 + 52 * len(labels))
    fig_next.show()
else:
    print("No gameweek left to play this season.")
''')

md("""
# 3 · Projected final table

The rest of the season is played out **10,000 times**. Every remaining fixture gets expected home and away goals
from the goals model of §2.1 (form + Elo, refitted on every result so far), with each club's form and rating held
at today's level. Scores are drawn from those rates and added to the real results; counting across the 10,000
final tables gives expected points and the chance of every finishing position (ties: points, goal difference,
goals scored). Scores use the Dixon-Coles adjustment, so low-scoring draws are as common as they really are.
Next gameweek's games allow for injuries and suspensions; later ones assume full squads, and transfers and
managerial changes are not foreseen, so the projection moves as results come in. Points deductions from
`config/points_deductions.csv` are taken off.
""")
code('''
fig_projection = fig_positions = fig_title_trend = fig_releg_trend = fig_backtest = None
N_SIMULATIONS = 10_000
SIM_FEATURES = NO_ODDS_FEATURES                                # no odds exist this far ahead
remaining = fixtures_live[~fixtures_live["finished"]][["HomeTeam", "AwayTeam", "gameweek"]]
# Skip fixtures whose result is already in: the FPL mirror can lag behind the results file
played_pairs = set(zip(matches_live["HomeTeam"], matches_live["AwayTeam"]))
remaining = remaining[[pair not in played_pairs for pair in zip(remaining["HomeTeam"], remaining["AwayTeam"])]]


def injuries_next_gameweek(fixtures, rates):
    """Allow for missing players in next gameweek's games only (injury news says little about later ones)."""
    soon = (fixtures["gameweek"] == next_gw).to_numpy()
    rates = rates.copy()
    if soon.any():
        rates[soon] = adjust_goal_rates(fixtures[soon], rates[soon], CLUB_AVAIL)
    return rates


projection, position_matrix, _ = project_season(history, LIVE_SEASON, remaining, goals_now[tuple(SIM_FEATURES)],
                                                SIM_FEATURES, n_sims=N_SIMULATIONS, rho=RHO, deductions=DEDUCTIONS,
                                                adjust_rates=injuries_next_gameweek)
n_clubs = len(projection)
print(f"{len(remaining)} fixtures left · {N_SIMULATIONS:,} simulated seasons")


def chance(p):
    """Probability as a short label: '–' for never, '<1%' and '>99%' at the extremes."""
    if p == 0:
        return "–"
    if p == 1:
        return "100%"
    return "<1%" if p < 0.005 else (">99%" if p > 0.995 else f"{p:.0%}")


projection_view = pd.DataFrame({
    "#": projection["projected_position"], "Club": projection["team"], "Pts now": projection["points_now"],
    "Projected pts": projection["expected_points"].round().astype(int).astype(str) + " (" +
                     projection["points_low"].round().astype(int).astype(str) + "–" +
                     projection["points_high"].round().astype(int).astype(str) + ")",
    "Title": projection["p_title"].map(chance), "Top 4": projection["p_top4"].map(chance),
    "Relegated": projection["p_relegation"].map(chance),
})
display(pl_table(projection_view, highlight_first=False))

zone = np.where(projection["projected_position"] <= 4, "#E0FDFF",
                np.where(projection["projected_position"] > n_clubs - 3, "#FFE3EC", "white"))
phone_view = projection_view.assign(**{"Projected pts": projection["expected_points"].round().astype(int)})
fig_projection = go.Figure(go.Table(                           # one line per row so it fits a phone screen
    columnwidth=[20, 108, 32, 32, 40, 40, 42],
    header=dict(values=[f"<b>{c}</b>" for c in ["#", "Club", "Now", "Proj", "Title", "Top4", "Down"]],
                fill_color=PL["purple"], font=dict(color="white", size=13), align="left", height=30),
    cells=dict(values=[phone_view[c] for c in phone_view.columns], fill_color=[zone] * 7,
               font=dict(color=PL["purple"], size=13), align="left", height=28),
))
fig_projection.update_layout(title=pl_title("Projected final table", f"{N_SIMULATIONS:,} simulated seasons · "
                                            f"{len(remaining)} games left · Proj = expected points"),
                             height=160 + 33 * n_clubs, margin=dict(l=10, r=10, t=90, b=10))   # room for wrapped names
fig_projection.show()

heat = position_matrix.reindex(projection["team"])
fig_positions = go.Figure(go.Heatmap(
    z=heat.to_numpy(), x=list(heat.columns), y=list(heat.index), colorscale=PL_SEQ, zmin=0, zmax=1,
    showscale=False, xgap=1, ygap=1,
    hovertemplate="<b>%{y}</b><br>Finishes %{x}: %{z:.1%}<extra></extra>"))
fig_positions.update_layout(title=pl_title("Chance of each position", "Darker = more likely · tap a square for the %"),
                            xaxis=dict(title="Final position", dtick=1, tickangle=0, tickfont=dict(size=9), showline=False),
                            yaxis=dict(autorange="reversed", showgrid=False), height=640)
fig_positions.show()
''')

md("""
### 3.2 · How the odds have moved
Each run adds its projection to `dashboard/projection_history.csv` (a re-run after the same gameweek replaces it),
so the title and relegation odds can be followed through the season.
""")
code('''
HISTORY_FILE = Path("dashboard/projection_history.csv")
record = projection[["team", "expected_points", "p_title", "p_top4", "p_relegation"]].assign(
    season=LIVE_SEASON, after_gw=finished_gw, run_date=RUN_TIME.date().isoformat())
past = pd.read_csv(HISTORY_FILE) if HISTORY_FILE.exists() else pd.DataFrame(columns=record.columns)
past = past[~((past["season"] == LIVE_SEASON) & (past["after_gw"] == finished_gw))]
odds_history = pd.concat([past, record], ignore_index=True).sort_values(["season", "after_gw", "team"])
odds_history.to_csv(HISTORY_FILE, index=False, float_format="%.4f")
trend = odds_history[odds_history["season"] == LIVE_SEASON]


def odds_trend(column, threshold, title, subtitle):
    """Line per club that has ever reached `threshold` for this outcome."""
    clubs = trend.groupby("team")[column].max().loc[lambda s: s >= threshold].sort_values(ascending=False).index
    fig = go.Figure()
    for club in clubs:
        d = trend[trend["team"] == club]
        fig.add_trace(go.Scatter(x=d["after_gw"], y=d[column], mode="lines+markers", name=club,
                                 line=dict(color=club_color(club), width=3),
                                 hovertemplate=f"<b>{club}</b><br>After GW %{{x}}: %{{y:.0%}}<extra></extra>"))
    fig.update_layout(title=pl_title(title, subtitle), xaxis=dict(title="After gameweek", dtick=1),
                      yaxis=dict(tickformat=".0%", range=[0, 1], title=""), height=420 + 22 * ((len(clubs) + 1) // 2),
                      legend=dict(orientation="h", y=-0.18, yanchor="top"))
    return fig


runs = trend["after_gw"].nunique()
print(f"{runs} projection(s) recorded for {LIVE_LABEL}")
if runs >= 2:
    fig_title_trend = odds_trend("p_title", 0.05, "Title odds over time", "Clubs that have reached 5%")
    fig_title_trend.show()
    fig_releg_trend = odds_trend("p_relegation", 0.10, "Relegation odds over time", "Clubs that have reached 10%")
    fig_releg_trend.show()
else:
    print("The trend charts appear from the second run onwards.")
''')

md("""
### 3.3 · How accurate is this?
The same method replayed on the last three finished seasons, stopped after as many matches as have been played
now: the goals model is trained only on matches before that point, then the rest of that season is simulated and
compared with the real final table. The simple alternative is each club's points per game so far × 38.
""")
code('''
cut = int(min(max(len(matches_live), 50), 330))               # same stage of the season as today
backtest = pd.DataFrame([backtest_projection(matches_hist, s, cut, make_goal_model, SIM_FEATURES, n_sims=2_000)
                         for s in HISTORY_SEASONS[-3:]])
display(pl_table(backtest.assign(**{"Dixon-Coles rho": backtest["Dixon-Coles rho"].map("{:.3f}".format)}),
                 precision=1, highlight_first=False))
fig_backtest = go.Figure([
    go.Bar(x=backtest["Season"], y=backtest[col], name=name, marker_color=color,
           text=[f"{v:.1f}" for v in backtest[col]], textposition="outside")
    for col, name, color in [("Projection MAE (points)", "Simulation", PL["purple"]),
                             ("Pace MAE (points)", "Points per game × 38", PL["grid"])]])
fig_backtest.update_layout(barmode="group", title=pl_title("Past projections: points error",
                                                           f"Average miss per club, projected after {cut} matches"),
                           yaxis_title="Points", height=440)
fig_backtest.show()
better = (backtest["Projection MAE (points)"] < backtest["Pace MAE (points)"]).sum()
takeaways(
    f"From this stage, the simulation's final points were off by {backtest['Projection MAE (points)'].mean():.1f} points per "
    f"club on average, against {backtest['Pace MAE (points)'].mean():.1f} for points-per-game pace "
    f"(better in {better} of {len(backtest)} seasons).",
    f"It named the champion in {backtest['Champion right'].sum()} of {len(backtest)} seasons and "
    f"{backtest['Relegated clubs right (of 3)'].sum()} of {3 * len(backtest)} relegated clubs.",
)
''')

md("""
# 4 · How is the model doing this season?

Every match this season is scored with the model **frozen at the start of the season** (trained on finished
seasons only), so the record below is an honest out-of-sample test, compared with the bookmakers' favourite and
"always home win".
""")
code('''
fig_tracker = fig_calib_live = fig_home_live = None
tracker_summary = pd.DataFrame()
if SEASON_STARTED:
    frozen_cols = selection_features                           # same features the model was chosen with
    frozen = outcome_candidates[best_outcome_name]().fit(hist_feat[frozen_cols], hist_feat["FTR"])
    live_eval = live_feat.merge(fixtures_live[["HomeTeam", "AwayTeam", "gameweek"]], on=["HomeTeam", "AwayTeam"], how="left")
    live_eval["gameweek"] = live_eval["gameweek"].ffill().fillna(1)
    proba = frozen.predict_proba(live_eval[frozen_cols])
    live_eval["model_pick"] = frozen.predict(live_eval[frozen_cols])
    has_odds = live_eval["p_home"].notna()
    live_eval["book_pick"] = np.where(has_odds, np.array(OUTCOMES)[live_eval[["p_home", "p_draw", "p_away"]]
                                                                     .fillna(0).to_numpy().argmax(axis=1)], None)

    by_gw = (live_eval.assign(model=live_eval["model_pick"] == live_eval["FTR"],
                              book=np.where(has_odds, live_eval["book_pick"] == live_eval["FTR"], np.nan),
                              home=live_eval["FTR"] == "H")
             .groupby("gameweek")[["model", "book", "home"]].agg(["sum", "count"]))
    fig_tracker = go.Figure()
    series = [("model", f"{best_outcome_name} (frozen)", PL["purple"]), ("home", "Always home win", PL["grey"])]
    if has_odds.any():
        series.insert(1, ("book", "Bookmakers' favourite", PL["pink"]))
    for key, name, color in series:
        cumulative = by_gw[(key, "sum")].cumsum() / by_gw[(key, "count")].cumsum()
        fig_tracker.add_trace(go.Scatter(x=by_gw.index, y=cumulative, mode="lines+markers", name=name,
                                         line=dict(color=color, width=3)))
    fig_tracker.update_layout(title=pl_title(f"Accuracy through {LIVE_LABEL}",
                                             "Share of results called correctly so far"),
                              xaxis_title="Gameweek", yaxis=dict(tickformat=".0%", title="Accuracy", range=[0, 1]),
                              height=480)
    fig_tracker.show()

    classes = list(frozen.classes_)
    tracker_summary = pd.DataFrame([
        {"Predictor": f"{best_outcome_name} (frozen at season start)",
         "Accuracy": accuracy_score(live_eval["FTR"], live_eval["model_pick"]),
         "Brier score": brier_score(live_eval["FTR"], proba, classes), "Matches": len(live_eval)},
        {"Predictor": "Always home win", "Accuracy": (live_eval["FTR"] == "H").mean(),
         "Brier score": np.nan, "Matches": len(live_eval)},
    ])
    if has_odds.any():
        odds_cols = {"H": "p_home", "D": "p_draw", "A": "p_away"}
        with_odds = live_eval[has_odds]
        tracker_summary.loc[len(tracker_summary)] = {
            "Predictor": "Bookmakers' favourite", "Accuracy": (with_odds["book_pick"] == with_odds["FTR"]).mean(),
            "Brier score": brier_score(with_odds["FTR"], with_odds[[odds_cols[c] for c in classes]].to_numpy(), classes),
            "Matches": len(with_odds)}
    display(pl_table(tracker_summary, precision=3))

    if len(live_eval) >= 60:                                       # too few matches makes calibration noise
        rel = reliability_table(live_eval["FTR"], proba, classes, n_bins=6)
        fig_calib_live = go.Figure([
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=PL["grey"]), name="Perfect"),
            go.Scatter(x=rel["Predicted chance"], y=rel["Observed frequency"], mode="lines+markers", name="This season",
                       line=dict(color=PL["pink"], width=3), marker=dict(size=10))])
        fig_calib_live.update_layout(title=pl_title("Calibration this season", "Says 40%, happens 40%?"),
                                     xaxis=dict(title="Predicted chance", tickformat=".0%", range=[0, 1]),
                                     yaxis=dict(title="Observed frequency", tickformat=".0%", range=[0, 1]), height=480)
        fig_calib_live.show()

    shares = pd.DataFrame({
        LIVE_LABEL: matches_live["FTR"].value_counts(normalize=True).reindex(OUTCOMES).fillna(0),
        "Past seasons": matches_hist["FTR"].value_counts(normalize=True).reindex(OUTCOMES).fillna(0),
    }).rename(index={"H": "Home win", "D": "Draw", "A": "Away win"})
    fig_home_live = go.Figure([go.Bar(x=shares.index, y=shares[c], name=c, marker_color=color,
                                      text=[f"{v:.0%}" for v in shares[c]], textposition="outside")
                               for c, color in [("Past seasons", PL["grid"]), (LIVE_LABEL, PL["purple"])]])
    fig_home_live.update_layout(barmode="group", title=pl_title("Home advantage",
                                                                "Share of results: this season vs past seasons"),
                                yaxis=dict(tickformat=".0%", range=[0, 0.6]), height=440)
    fig_home_live.show()
''')

md("""
# 5 · Fantasy Premier League

### 5.1 · Pre-season forecast
The points model from the 10-season notebook (gradient boosting on each player's history and Gameweek-1 club and
price), trained on every finished season and applied to this season's Gameweek-1 squads. It is the starting point
that §6 updates with the points scored so far.
""")
code('''
players = fpl_live["players"].copy()
fpl_raw, _ = load_fpl_raw(FPL_HISTORY, matches_hist)
fpl_players = clean_fpl_players(fpl_raw)
gw1_squads = load_gw1_squads(FPL_HISTORY + [LIVE_SEASON], matches_hist)
if not (gw1_squads["season_start_year"] == LIVE_YEAR).any():
    # No Gameweek-1 file yet for this season: use each player's club now and their starting price
    gw1_squads = pd.concat([gw1_squads, pd.DataFrame({"player_id": players["player_id"], "season_start_year": LIVE_YEAR,
                                                      "start_team": players["team"], "start_price": players["start_cost"]})])
panel = build_player_panel(fpl_players, standings_hist, gw1_squads)
preseason_model = make_points_pipeline().fit(panel["player_lagged"][points_feature_cols],
                                             panel["player_lagged"]["total_points"])
projection = panel["projection_rows"]
preseason = pd.Series(np.clip(preseason_model.predict(projection[points_feature_cols]), 0, None),
                      index=projection["player_id"].to_numpy())
players["preseason_points"] = players["player_id"].map(preseason.groupby(level=0).max())
print(f"Pre-season forecasts for {players['preseason_points'].notna().sum():,} of {len(players):,} players "
      f"(the rest had no FPL season last year and start from a positional prior)")
''')

md("### 5.2 · Season so far")
code('''
played = players[players["minutes"] > 0].copy()
top = played.nlargest(20, "total_points").iloc[::-1]
fig_fpl_leaders = go.Figure(go.Bar(
    x=top["total_points"], y=top["web_name"], orientation="h", marker_color=[POS_COLORS[p] for p in top["position"]],
    text=top["total_points"], textposition="outside", cliponaxis=False,
    customdata=top[["player", "team", "now_cost"]].to_numpy(),
    hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>%{x} pts · £%{customdata[2]}m<extra></extra>"))
fig_fpl_leaders.update_layout(title=pl_title(f"FPL leaders after GW {finished_gw}", "Colour = position"),
                              yaxis=dict(showgrid=False), xaxis_title="FPL points", height=640)
fig_fpl_leaders.show()

fig_value = px.scatter(played, x="now_cost", y="total_points", color="position", hover_name="player",
                       color_discrete_map=POS_COLORS, category_orders={"position": POS_ORDER}, opacity=0.75,
                       hover_data={"team": True, "now_cost": ":.1f", "total_points": True, "position": False},
                       labels={"now_cost": "Price now (£m)", "total_points": "FPL points", "position": "Position"})
fig_value.update_layout(title=pl_title("Points vs price", "Top-left = the best value · search a player below"),
                        height=560)
fig_value.show()

attackers = played[played["expected_goals"] >= 1].copy()
attackers["goals_minus_xg"] = attackers["goals_scored"] - attackers["expected_goals"]
fig_xg = px.scatter(attackers, x="expected_goals", y="goals_scored", color="position", hover_name="player",
                    color_discrete_map=POS_COLORS, category_orders={"position": POS_ORDER}, opacity=0.8,
                    hover_data={"team": True, "goals_minus_xg": ":+.1f", "position": False},
                    labels={"expected_goals": "Expected goals (xG)", "goals_scored": "Goals", "position": "Position"})
top_xg = float(max(attackers["expected_goals"].max(), attackers["goals_scored"].max(), 1)) if len(attackers) else 1
fig_xg.add_shape(type="line", x0=0, y0=0, x1=top_xg, y1=top_xg, line=dict(dash="dash", color=PL["grey"]))
fig_xg.update_layout(title=pl_title("Goals vs xG",
                                    "Above the line = finishing better than the chances"), height=560)
fig_xg.show()

forecast_check = played.dropna(subset=["preseason_points"]).copy()
forecast_check["expected_so_far"] = forecast_check["preseason_points"] / GAMEWEEKS * max(finished_gw, 1)
fig_forecast = px.scatter(forecast_check, x="expected_so_far", y="total_points", color="position", hover_name="player",
                          color_discrete_map=POS_COLORS, category_orders={"position": POS_ORDER}, opacity=0.75,
                          hover_data={"team": True, "expected_so_far": ":.0f", "position": False},
                          labels={"expected_so_far": "Pre-season forecast, pro rata (pts)", "total_points": "Actual points",
                                  "position": "Position"})
top_fc = float(max(forecast_check["expected_so_far"].max(), forecast_check["total_points"].max(), 1)) if len(forecast_check) else 1
fig_forecast.add_shape(type="line", x0=0, y0=0, x1=top_fc, y1=top_fc, line=dict(dash="dash", color=PL["grey"]))
fig_forecast.update_layout(title=pl_title("Forecast vs reality",
                                          f"Forecast scaled to {finished_gw} gameweeks · above the line = beating it"),
                           height=560)
fig_forecast.show()

moves = pd.concat([players.nlargest(10, "price_change"), players.nsmallest(10, "price_change")])
moves = moves[moves["price_change"] != 0].drop_duplicates("player_id").sort_values("price_change")
fig_prices = go.Figure(go.Bar(
    x=moves["price_change"], y=moves["web_name"] + " " + moves["price_change"].map("{:+.1f}".format), orientation="h",
    marker_color=np.where(moves["price_change"] > 0, PL["green_dk"], PL["pink"]),
    customdata=moves[["player", "team", "start_cost", "now_cost"]].to_numpy(),
    hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>£%{customdata[2]:.1f}m → £%{customdata[3]:.1f}m<extra></extra>"))
fig_prices.update_layout(title=pl_title("FPL price changes", "Since the season started, £m · rises in green"),
                         yaxis=dict(showgrid=False), xaxis_title="Change (£m)", height=620)
fig_prices.show()
''')

md("""
# 6 · Captain and squad

Each player's **points per gameweek for the rest of the season** blends the pre-season forecast with the points
scored so far (the forecast counts as 8 gameweeks of evidence, so it fades as the season goes on). Next gameweek's
expectation multiplies that rate by fixture difficulty (opponent strength, home or away; summed in a double
gameweek) and by the chance of playing from FPL's injury news.
""")
code('''
fig_captain_next = fig_squad = None
players["rate"] = rest_of_season_rate(players, finished_gw)
remaining_gws = GAMEWEEKS - finished_gw
players["rest_points"] = players["rate"] * remaining_gws * np.where(players["status"] == "u", 0, 1)
strength = club_strength_now(table_live, prev_ppm) if SEASON_STARTED else prev_ppm
if next_gw:
    players = next_gameweek_points(players, "rate", upcoming_fixtures(fixtures_live, next_gw), strength)
    # Goalkeepers rarely haul big scores, so FPL managers almost never captain one: shortlist outfield players only
    picks = players[players["position"] != "GK"].nlargest(10, "next_gw_points").iloc[::-1]
    fig_captain_next = go.Figure(go.Bar(
        x=picks["next_gw_points"], y=picks["web_name"], orientation="h",
        marker_color=[POS_COLORS[p] for p in picks["position"]], text=picks["next_opponent"], textposition="inside",
        insidetextanchor="start", textfont=dict(color="white"),
        customdata=picks[["player", "team", "now_cost", "next_opponent"]].to_numpy(),
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]} · £%{customdata[2]}m<br>v %{customdata[3]}"
                      "<br>Expected %{x:.1f} pts<extra></extra>"))
    fig_captain_next.update_layout(title=pl_title(f"Captain picks, GW {next_gw}",
                                                  "Expected points before doubling · opponent in the bar"),
                                   xaxis_title="Expected points", yaxis=dict(showgrid=False), height=520)
    fig_captain_next.show()
else:
    players["next_gw_points"], players["next_opponent"] = 0.0, "season over"

# FPL forecast tracker: score last gameweek's forecasts, then save this gameweek's (only before it starts)
FORECASTS_PATH = Path("dashboard/fpl_forecast_history.csv")
forecasts = pd.read_csv(FORECASTS_PATH) if FORECASTS_PATH.exists() else pd.DataFrame(columns=FORECAST_COLUMNS)
forecasts = score_fpl_forecasts(forecasts, players, LIVE_SEASON, finished_gw)
gw_started = next_gw and len(upcoming_fixtures(fixtures_live, next_gw)) < (fixtures_live["gameweek"] == next_gw).sum()
if next_gw and not gw_started:
    forecasts = record_fpl_forecasts(forecasts, players, LIVE_SEASON, next_gw, RUN_TIME.date().isoformat(), finished_gw)
forecasts.to_csv(FORECASTS_PATH, index=False)
fpl_accuracy = fpl_forecast_accuracy(forecasts[forecasts["season"] == LIVE_SEASON])
fig_fpl_accuracy = None
if len(fpl_accuracy):
    display(pl_table(fpl_accuracy, precision=2, highlight_first=False))
    gw_labels = "GW " + fpl_accuracy["gameweek"].astype(str)
    fig_fpl_accuracy = go.Figure([
        go.Bar(x=gw_labels, y=fpl_accuracy[col], name=name, marker_color=color,
               text=[f"{v:.2f}" for v in fpl_accuracy[col]], textposition="outside")
        for col, name, color in [("model_mae", "Model", PL["purple"]), ("baseline_mae", "Points per game so far", PL["grid"])]])
    fig_fpl_accuracy.update_layout(barmode="group", yaxis_title="Average miss (points)", height=440,
                                   title=pl_title("FPL forecasts: average miss per player",
                                                  "Top 200 forecasts each gameweek · lower is better"),
                                   legend=dict(orientation="h", y=-0.15))
    fig_fpl_accuracy.show()
else:
    print("No FPL forecast scored yet: the first is scored after the gameweek it was made for.")

pool = players[(players["status"] != "u") & ((players["minutes"] > 0) | players["preseason_points"].notna())]
fpl_squad = pick_fpl_squad(pool, "rest_points", price_col="now_cost")
starters = fpl_squad[fpl_squad["starter"]].copy()
outfield = starters[starters["position"] != "GK"]
starters["captain"] = starters["player_id"] == outfield.loc[outfield["next_gw_points"].idxmax(), "player_id"]
squad_cost = fpl_squad["now_cost"].sum()
counts = starters["position"].value_counts()
formation = f"{counts.get('DEF', 0)}-{counts.get('MID', 0)}-{counts.get('FWD', 0)}"
captain = starters[starters["captain"]].iloc[0]
fig_squad = draw_xi_pitch(starters, "rest_points", f"Rest-of-season squad · {formation}",
                          f"£{squad_cost:.1f}m at today's prices · number = projected points over the last "
                          f"{remaining_gws} gameweeks · (C) = captain for gameweek {next_gw or '—'}")
fig_squad.show()
display(pl_table(fpl_squad.assign(Role=np.where(fpl_squad["player_id"] == captain["player_id"], "Captain",
                                                np.where(fpl_squad["starter"], "Starter", "Bench")))
                 [["Role", "position", "player", "team", "now_cost", "total_points", "rest_points", "next_opponent"]]
                 .rename(columns={"now_cost": "£m", "total_points": "Points so far", "rest_points": "Projected rest of season",
                                  "next_opponent": "Next"}), precision=1, highlight_first=False))
''')

md("""
### 6.3 · Your FPL team

Set your FPL team ID (the number in the address of your FPL "Points" page) as `FPL_TEAM_ID`: an environment
variable, or a repository variable for the scheduled refresh. The notebook reads your team at the last deadline,
counts your free transfers from your transfer history, and suggests transfers judged on the next five
gameweeks (free ones when they gain more than half a point, one four-point hit only if it gains more than 4.5),
then the captain, vice-captain, starting XI and bench order for the coming gameweek. Selling prices are taken as
today's prices, because the public API does not show what you paid.
""")
code('''
FPL_TEAM_ID = os.environ.get("FPL_TEAM_ID", "").strip()
my_briefing, my_moves, my_lineup, fig_my_team = "", pd.DataFrame(), pd.DataFrame(), None
if not FPL_TEAM_ID:
    print("No FPL_TEAM_ID set: skipping the personal briefing.")
elif not next_gw:
    print("The season is over: no briefing.")
elif gw_started:
    print(f"Gameweek {next_gw} is under way: the briefing comes with the next refresh after it ends.")
else:
    try:
        HORIZON = list(range(next_gw, min(next_gw + 5, GAMEWEEKS + 1)))
        players["horizon_points"] = horizon_points(players, "rate", fixtures_live, strength, HORIZON)
        my_raw = load_my_team(FPL_TEAM_ID, finished_gw)               # the team as it stood at the last deadline
        my_free = free_transfers(my_raw["history"], next_gw)
        my_bank = bank(my_raw)
        my_moves, my_new_squad, my_bank_after = suggest_transfers(my_squad(my_raw, players), players, my_bank, my_free)
        my_lineup = best_lineup(my_new_squad)
        my_name = my_raw["entry"].get("name") or "Your team"
        my_briefing = briefing_markdown(my_name, next_gw, my_lineup, my_moves, my_free, my_bank, len(HORIZON))
        SOURCES["Your FPL team"] = "FPL API"
        display(Markdown(my_briefing))
        starters_mine = my_lineup[my_lineup["role"] != "Bench"].assign(captain=lambda d: d["role"] == "Captain")
        fig_my_team = draw_xi_pitch(starters_mine, "next_gw_points", f"{my_name} · gameweek {next_gw}",
                                    "After the suggested transfers · number = expected points · (C) = captain")
        fig_my_team.show()
    except Exception as exc:                                          # never let this stop the refresh
        SOURCES["Your FPL team"] = "not available"
        print(f"Could not build the briefing: {type(exc).__name__}: {exc}")
Path("fpl_briefing.md").write_text(my_briefing, encoding="utf-8")    # posted as an issue comment by the workflow
''')

md("# 7 · Dashboard and summary")
code('''
figure = lambda name: globals().get(name)
source_text = " · ".join(f"{k}: {v}" for k, v in SOURCES.items())
dashboard_path = write_dashboard(
    {
        "Table": [("Live league table", figure("fig_table")), ("The race", figure("fig_race")),
                  ("Club strength (Elo)", figure("fig_elo"))],
        "Final table": [("Projected final table", figure("fig_projection")),
                        ("Chance of each position", figure("fig_positions")),
                        ("Title odds over time", figure("fig_title_trend")),
                        ("Relegation odds over time", figure("fig_releg_trend")),
                        ("How accurate is this?", figure("fig_backtest"))],
        f"Gameweek {next_gw or '—'}": [("Result probabilities", figure("fig_next")),
                                       ("Captain shortlist", figure("fig_captain_next"))],
        "Model tracker": [("Accuracy this season", figure("fig_tracker")), ("Calibration", figure("fig_calib_live")),
                          ("Home advantage", figure("fig_home_live"))],
        "FPL": [("Points leaders", figure("fig_fpl_leaders")), ("Points vs price", figure("fig_value")),
                ("Goals vs xG", figure("fig_xg")), ("Pre-season forecast vs reality", figure("fig_forecast")),
                ("Price changes", figure("fig_prices")), ("Squad for the rest of the season", figure("fig_squad")),
                ("How accurate are the FPL forecasts?", figure("fig_fpl_accuracy"))],
        **({"My team": [("Suggested team for gameweek " + str(next_gw), figure("fig_my_team"))]} if fig_my_team else {}),
    },
    "dashboard/live.html",
    title=f"Premier League live · {LIVE_LABEL}",
    subtitle=f"After {PROGRESS}: the table, the projected final table, next gameweek's predictions, "
             "how the models are doing, and FPL picks.",
    author="Done by Chin Guan Chung",
    links=[("← 10-season analysis (2015/16 – 2024/25)", "index.html")],
    note=f"Updated {RUN_TIME:%d %b %Y, %H:%M} UTC · {source_text}",
    footer="Data: football-data.co.uk · official FPL API · vaastav/Fantasy-Premier-League. "
           "Educational analysis, not betting advice.",
)
print(f"✓ Dashboard written to {dashboard_path.as_posix()} ({dashboard_path.stat().st_size / 1e6:.1f} MB)")

# Gameweek picker: save this page as "after gameweek N" (only between gameweeks, so a copy never holds a half-played
# week) and add the drop-down that switches between the latest page and every saved gameweek
saved = archive_live_page("dashboard", LIVE_SEASON, 0 if gw_started else finished_gw)
print("Saved gameweeks:", saved or "none yet")
''')
code('''
def md_table(df, floats="{:.2f}"):
    """A DataFrame as a GitHub Markdown table (no extra dependency)."""
    fmt = lambda v: ("—" if pd.isna(v) else floats.format(v)) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\\n".join(lines)


summary = [f"# Premier League live · {LIVE_LABEL}", "",
           f"_Updated {RUN_TIME:%d %b %Y, %H:%M} UTC, after {PROGRESS}. Interactive charts: "
           f"[dashboard/live.html](live.html)._", ""]
if SEASON_STARTED:
    summary += ["## Table", "", md_table(table_live[["Position", "team", "MP", "W", "D", "L", "GD", "Points", "Form"]]
                                         .rename(columns={"Position": "#", "team": "Club", "Points": "Pts"})), ""]
if len(projection):
    summary += ["## Projected final table", "", f"_{N_SIMULATIONS:,} simulations of the {len(remaining)} games left; "
                "points range covers 80% of outcomes._", "", md_table(projection_view), ""]
if len(next_predictions):
    summary += [f"## Gameweek {next_gw} predictions", "",
                md_table(next_predictions[["Home", "Away", "Home win", "Draw", "Away win", "Predicted score"]]
                         .assign(**{c: next_predictions[c].map("{:.0%}".format) for c in ["Home win", "Draw", "Away win"]})), ""]
if len(tracker_summary):
    summary += ["## Model tracker (pre-season model, this season's matches)", "",
                md_table(tracker_summary.assign(Accuracy=tracker_summary["Accuracy"].map("{:.1%}".format))), ""]
summary += ["## FPL", "", f"* Captain pick for gameweek {next_gw or '—'}: **{captain['player']}** ({captain['team']}, "
            f"v {captain['next_opponent']}, {captain['next_gw_points']:.1f} expected points)",
            f"* Rest-of-season squad: {formation}, £{squad_cost:.1f}m"]
if len(fpl_accuracy):
    last = fpl_accuracy.iloc[-1]
    summary += [f"* Forecasts for gameweek {last['gameweek']}: off by {last['model_mae']:.2f} points per player on average "
                f"(points per game so far: {last['baseline_mae']:.2f}); captain {last['captain']} scored "
                f"{last['captain_points']:.0f} (best: {last['best_points']:.0f})"]
if my_briefing:
    summary += ["", my_briefing.replace("## ", "## My FPL team · ", 1)]
summary += ["",
            "## Sources this run", ""] + [f"* {k}: {v}" for k, v in SOURCES.items()] + [""]
Path("dashboard/live_summary.md").write_text("\\n".join(summary), encoding="utf-8")
print("✓ Summary written to dashboard/live_summary.md")

# Run status for the workflow: any source that fell back to its backup is reported as a GitHub issue
EXPECTED = {"FPL players and fixtures": "FPL API", f"Results {LIVE_LABEL}": "football-data.co.uk",
            "Results, past seasons": "football-data.co.uk", "Upcoming odds": "football-data.co.uk"}
problems = [f"{k}: {SOURCES[k]}" for k, want in EXPECTED.items()
            if k in SOURCES and (not str(SOURCES[k]).startswith(want) or "missing" in str(SOURCES[k]))]
Path("run_status.json").write_text(json.dumps({"updated": RUN_TIME.isoformat(), "after": PROGRESS,
                                               "sources": SOURCES, "problems": problems}, indent=2))
print("Backup sources used:", problems or "none")
''')

for i, cell in enumerate(cells):
    cell["id"] = f"cell-{i:02d}"   # stable ids keep the notebook's diffs small between rebuilds

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
nbformat.write(nb, sys.argv[1])
print("written", sys.argv[1], len(cells), "cells")
