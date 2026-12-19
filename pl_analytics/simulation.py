"""Final-table projection: play out the rest of a season many times with the Poisson goals model.

1. Every club's *current state* (form over its last five matches, matches played, Elo rating) is read from
   the results so far, and turned into the same pre-match features the match models use (features.py).
2. The goals model gives each remaining fixture an expected number of home and away goals.
3. Scores are drawn from those Poisson rates many times; each draw, added to the real results, is one
   possible final table (points, then goal difference, then goals scored, then a coin toss).
4. Counting across the draws gives expected points and the chance of every finishing position.

Club strength is held at today's level for the rest of the season: injuries, transfers and managerial
changes are not foreseen, so the projection moves as new results arrive.
"""
import numpy as np
import pandas as pd

from .features import ELO_START, FORM_COLS, ROLLING_SOURCES, build_match_features, league_table

DEFAULT_SIMULATIONS = 10_000


# ── Club state → features for any number of future fixtures ─────────────────
def club_states(history):
    """Form, matches played and Elo for every club after the last match in `history`.

    Mirrors build_match_features: form is the mean of the club's last five matches (any season), and Elo is
    the rating after the latest result. Returns (DataFrame indexed by club with FORM_COLS, Elo dict).
    """
    _, ratings = build_match_features(history)
    rows = []
    for side, team_col, gf, ga, win_code in [("home", "HomeTeam", "FTHG", "FTAG", "H"), ("away", "AwayTeam", "FTAG", "FTHG", "A")]:
        r = history[["match_id", "match_date", team_col, gf, ga, "FTR"]].rename(columns={team_col: "team", gf: "gf", ga: "ga"})
        r["points"] = np.select([r["FTR"] == win_code, r["FTR"] == "D"], [3, 1], default=0)
        r["win_flag"] = (r["FTR"] == win_code).astype(int)
        rows.append(r)
    played = pd.concat(rows, ignore_index=True)
    played["gd"] = played["gf"] - played["ga"]
    played = played.sort_values(["team", "match_date", "match_id"])
    last5 = played.groupby("team").tail(5).groupby("team")
    state = pd.DataFrame({f"form_{label}_5": last5[raw].mean() for raw, label in ROLLING_SOURCES.items()})
    state["matches_played_before"] = played.groupby("team").size()
    return state[FORM_COLS], ratings


def fixture_features(history, fixtures):
    """Pre-match features for future `fixtures` (HomeTeam, AwayTeam), every one as of today.

    For the next fixture of each club this equals live.upcoming_match_features; for later fixtures it holds the
    club's form and rating at today's level instead of guessing the results in between. A club with no
    history yet (promoted, before its first game) gets no form and the lowest current Elo rating of the season's
    clubs, as build_match_features gives promoted clubs.
    """
    state, ratings = club_states(history)
    latest_season = history.loc[history["match_date"].idxmax(), "season"]
    season_clubs = set(history.loc[history["season"] == latest_season, ["HomeTeam", "AwayTeam"]].to_numpy().ravel())
    floor = min((ratings[c] for c in season_clubs if c in ratings), default=ELO_START)
    out = fixtures[["HomeTeam", "AwayTeam"]].reset_index(drop=True).copy()
    for side, col in [("home", "HomeTeam"), ("away", "AwayTeam")]:
        side_state = state.reindex(out[col]).reset_index(drop=True).add_prefix(f"{side}_")
        side_state[f"{side}_matches_played_before"] = side_state[f"{side}_matches_played_before"].fillna(0)
        out = pd.concat([out, side_state], axis=1)
        out[f"{side}_elo"] = out[col].map(ratings).fillna(floor)
    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    for col in ["p_home", "p_draw", "p_away", "p_over25"]:
        out[col] = np.nan                                     # no odds this far ahead
    return out


# ── Monte Carlo season ───────────────────────────────────────────────────────
def simulate_final_tables(played, remaining, home_rate, away_rate, n_sims=DEFAULT_SIMULATIONS, seed=42):
    """Play out `remaining` fixtures n_sims times and return the finishing position of every club in every run.

    played: results so far this season (HomeTeam, AwayTeam, FTHG, FTAG, FTR).
    remaining: fixtures still to play (HomeTeam, AwayTeam), with expected goals home_rate / away_rate.
    Returns (clubs, positions) where positions[i, s] is club i's finishing position (1 = champion) in run s,
    plus the simulated points as a third value for expected-points summaries.
    """
    rng = np.random.default_rng(seed)
    base = league_table(played) if len(played) else pd.DataFrame(columns=["team", "Points", "GD", "GF"])
    clubs = sorted(set(base["team"]) | set(remaining["HomeTeam"]) | set(remaining["AwayTeam"]))
    index = {club: i for i, club in enumerate(clubs)}
    n = len(clubs)

    def current(col):
        return base.set_index("team")[col].reindex(clubs).fillna(0).to_numpy(float)[:, None]

    points = np.repeat(current("Points"), n_sims, axis=1)
    gd = np.repeat(current("GD"), n_sims, axis=1)
    gf = np.repeat(current("GF"), n_sims, axis=1)

    if len(remaining):
        home_goals = rng.poisson(np.asarray(home_rate, float)[:, None], size=(len(remaining), n_sims))
        away_goals = rng.poisson(np.asarray(away_rate, float)[:, None], size=(len(remaining), n_sims))
        home_pts = np.where(home_goals > away_goals, 3, np.where(home_goals == away_goals, 1, 0))
        away_pts = np.where(away_goals > home_goals, 3, np.where(home_goals == away_goals, 1, 0))
        home_idx = remaining["HomeTeam"].map(index).to_numpy()
        away_idx = remaining["AwayTeam"].map(index).to_numpy()
        for k in range(len(remaining)):                      # accumulate fixture by fixture (rows are clubs)
            h, a = home_idx[k], away_idx[k]
            points[h] += home_pts[k]
            points[a] += away_pts[k]
            gd[h] += home_goals[k] - away_goals[k]
            gd[a] += away_goals[k] - home_goals[k]
            gf[h] += home_goals[k]
            gf[a] += away_goals[k]

    # Rank by points, then goal difference, then goals scored, then a random tie-break
    key = points * 1e8 + (gd + 1000) * 1e4 + gf + rng.random(points.shape)
    order = np.argsort(-key, axis=0)                         # order[p, s] = club in position p+1 in run s
    positions = np.empty_like(order)
    positions[order, np.arange(n_sims)[None, :]] = np.arange(1, n + 1)[:, None]
    return clubs, positions, points


def summarise_simulations(clubs, positions, points, played, top=4, relegated=3):
    """Projected table: points now, expected final points, and the chance of each outcome."""
    n = len(clubs)
    base = league_table(played).set_index("team") if len(played) else pd.DataFrame()
    summary = pd.DataFrame({
        "team": clubs,
        "points_now": [int(base["Points"].get(c, 0)) if len(base) else 0 for c in clubs],
        "expected_points": points.mean(axis=1),
        "points_low": np.percentile(points, 10, axis=1),
        "points_high": np.percentile(points, 90, axis=1),
        "expected_position": positions.mean(axis=1),
        "p_title": (positions == 1).mean(axis=1),
        f"p_top{top}": (positions <= top).mean(axis=1),
        "p_relegation": (positions > n - relegated).mean(axis=1),
    })
    summary = summary.sort_values(["expected_points", "expected_position"], ascending=[False, True]).reset_index(drop=True)
    summary.insert(0, "projected_position", np.arange(1, n + 1))
    return summary


def position_probabilities(clubs, positions):
    """Club × finishing position matrix of probabilities (rows sum to 1)."""
    n = len(clubs)
    matrix = np.stack([(positions == p).mean(axis=1) for p in range(1, n + 1)], axis=1)
    return pd.DataFrame(matrix, index=clubs, columns=range(1, n + 1))


def project_season(history, season, remaining, goal_model, feature_cols, n_sims=DEFAULT_SIMULATIONS, seed=42):
    """One call: features for the remaining fixtures → expected goals → simulated final tables → summary.

    history: every result up to now (all seasons); season: the season being projected; goal_model: a fitted
    two-output goals model (home, away) using feature_cols. Returns (summary, position matrix, rates).
    """
    played = history[history["season"] == season]
    features = fixture_features(history, remaining)
    rates = np.clip(goal_model.predict(features[feature_cols]), 0.05, None)
    clubs, positions, points = simulate_final_tables(played, remaining, rates[:, 0], rates[:, 1], n_sims, seed)
    return summarise_simulations(clubs, positions, points, played), position_probabilities(clubs, positions), rates


def backtest_projection(matches, season, cut_after, goal_model_factory, feature_cols, n_sims=2_000, seed=42):
    """Project a finished season from part-way through and compare with how it really ended.

    Trains the goals model only on matches before the cut, so nothing after it leaks in. Returns a dict with
    the mean absolute error of projected final points, the same for the simple "points per game so far × 38"
    pace, and how often the projected champion and the projected relegated clubs were right.
    """
    season_matches = matches[matches["season"] == season].sort_values(["match_date", "match_id"])
    cut_date = season_matches.iloc[cut_after - 1]["match_date"]
    before = matches[(matches["match_date"] <= cut_date)]
    before = before[(before["season"] != season) | before.index.isin(season_matches.index[:cut_after])]
    remaining = season_matches.iloc[cut_after:][["HomeTeam", "AwayTeam"]]
    train, _ = build_match_features(before.sort_values("match_id").reset_index(drop=True))
    model = goal_model_factory().fit(train[feature_cols], train[["FTHG", "FTAG"]])
    summary, _, _ = project_season(before.sort_values("match_id").reset_index(drop=True), season, remaining, model,
                                   feature_cols, n_sims, seed)

    final = league_table(season_matches).set_index("team")
    games = season_matches.groupby("HomeTeam").size() + season_matches.groupby("AwayTeam").size()
    so_far = league_table(season_matches.iloc[:cut_after]).set_index("team")
    pace = so_far["Points"] / so_far["MP"] * games.reindex(so_far.index)
    s = summary.set_index("team")
    n = len(final)
    return {
        "Season": season, "Projected from match": cut_after,
        "Projection MAE (points)": float((s["expected_points"] - final["Points"].reindex(s.index)).abs().mean()),
        "Pace MAE (points)": float((pace - final["Points"].reindex(pace.index)).abs().mean()),
        "Champion right": s["p_title"].idxmax() == final.index[0],
        "Relegated clubs right (of 3)": len(set(s.nlargest(3, "p_relegation").index) & set(final.index[n - 3:])),
    }
