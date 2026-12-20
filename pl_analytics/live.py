"""The season in progress: refreshed loaders with fallbacks, upcoming-fixture features and FPL projections.

Used by the live-season notebook, which a scheduled GitHub Actions run re-executes twice a week. Every
loader prefers the freshest source and falls back to a slower one, and reports which source it used:

  match results  football-data.co.uk (results, shots, odds) → FPL fixture list (scores only)
  FPL players    official FPL API (live)                    → vaastav/Fantasy-Premier-League (lags weeks)
  FPL fixtures   official FPL API                           → vaastav/Fantasy-Premier-League

Nothing here looks at a match's own result when building its features: the leakage rules of features.py
still hold for the fixtures that have not been played yet.
"""
import json
import warnings
from datetime import date

import numpy as np
import pandas as pd

from .data import (
    FPL_BASE_URL, MATCH_URL_TEMPLATE, POSITIONS, TEAM_ALIASES, download_cached, load_match_season,
    map_position, read_csv_cached, season_code, season_label,
)
from .features import build_match_features

FPL_API_URL = "https://fantasy.premierleague.com/api"
FOOTBALL_DATA_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"   # upcoming matches with odds
GAMEWEEKS = 38
FIRST_FIXTURES_SEASON = "2019-20"            # first season with fixtures.csv and teams.csv in the FPL data repository
UNAVAILABLE = {"i", "s", "u", "n"}           # FPL status: injured, suspended, left the club, not available


# ── Which season is live? ────────────────────────────────────────────────────
def current_season_label(today=None):
    """The season in progress (or about to start): seasons start in August, so July 2026 still counts as 2025-26."""
    today = today or date.today()
    return season_label(today.year if today.month >= 8 else today.year - 1)


def seasons_between(first, last):
    """['2015-16', ..., '2025-26'] from two season labels, inclusive."""
    return [season_label(year) for year in range(int(first[:4]), int(last[:4]) + 1)]


def club_name(name):
    """FPL club name → football-data.co.uk club name ('Man Utd' → 'Man United')."""
    return TEAM_ALIASES.get(name, name)


# ── FPL: official API first, community mirror second ─────────────────────────
def read_json_cached(url, cache_name, refresh=True):
    with open(download_cached(url, cache_name, refresh), encoding="utf-8") as handle:
        return json.load(handle)


def load_fpl_live(season):
    """Live FPL players, clubs and fixtures for `season`.

    Returns a dict: players (one row per player, stable `player_id`), teams ({FPL id → club}), fixtures (every
    fixture with gameweek, clubs and score if played), finished_gw, next_gw and source.
    """
    errors = []
    for source, loader in [("FPL API", _fpl_from_api), ("FPL data repository", _fpl_from_repository)]:
        try:
            raw = loader(season)
            break
        except Exception as exc:
            errors.append(f"{source}: {type(exc).__name__}: {exc}")
    else:
        raise RuntimeError("No live FPL data could be loaded. " + " | ".join(errors))
    if errors:
        warnings.warn(f"Live FPL data from {source} (fallback). Failed: " + " | ".join(errors))

    teams = {int(i): club_name(n) for i, n in zip(raw["teams"]["id"], raw["teams"]["name"])}
    players = tidy_fpl_players(raw["players"], teams)
    fixtures = tidy_fpl_fixtures(raw["fixtures"], teams)
    finished_gw, next_gw = gameweek_status(fixtures, raw.get("events"))
    return {"players": players, "teams": teams, "fixtures": fixtures, "finished_gw": finished_gw,
            "next_gw": next_gw, "source": source}


def _fpl_from_api(season):
    bootstrap = read_json_cached(f"{FPL_API_URL}/bootstrap-static/", f"fpl_api_{season}_bootstrap.json")
    fixtures = read_json_cached(f"{FPL_API_URL}/fixtures/", f"fpl_api_{season}_fixtures.json")
    events = pd.DataFrame(bootstrap["events"])
    # The API always serves the current game: make sure that is the season asked for
    first_deadline = pd.to_datetime(events["deadline_time"]).min()
    if season_label(first_deadline.year) != season:
        raise ValueError(f"the FPL API is serving {season_label(first_deadline.year)}, not {season}")
    return {"players": pd.DataFrame(bootstrap["elements"]), "teams": pd.DataFrame(bootstrap["teams"]),
            "fixtures": pd.DataFrame(fixtures), "events": events}


def _fpl_from_repository(season):
    base = f"{FPL_BASE_URL}/{season}"
    return {"players": read_csv_cached(f"{base}/players_raw.csv", f"fpl_{season}_players_raw.csv", refresh=True),
            "teams": read_csv_cached(f"{base}/teams.csv", f"fpl_{season}_teams.csv", refresh=True),
            "fixtures": read_csv_cached(f"{base}/fixtures.csv", f"fpl_{season}_fixtures.csv", refresh=True)}


def tidy_fpl_players(raw, teams):
    """One row per player with the columns the live notebook uses (prices in £m)."""
    num = lambda col: pd.to_numeric(raw[col], errors="coerce") if col in raw else pd.Series(np.nan, index=raw.index)
    players = pd.DataFrame({
        "player_id": num("code"),                                  # stable across seasons, unlike `id`
        "element": num("id"),
        "player": (raw["first_name"].fillna("").astype(str) + " " + raw["second_name"].fillna("").astype(str)).str.strip(),
        "web_name": raw["web_name"],
        "position": map_position(raw["element_type"]),
        "team": num("team").map(teams),
        "total_points": num("total_points"),
        "minutes": num("minutes"),
        "starts": num("starts"),
        "goals_scored": num("goals_scored"),
        "assists": num("assists"),
        "expected_goals": num("expected_goals"),
        "expected_assists": num("expected_assists"),
        "now_cost": num("now_cost") / 10,
        "start_cost": (num("now_cost") - num("cost_change_start").fillna(0)) / 10,
        "form": num("form"),
        "selected_by_percent": num("selected_by_percent"),
        "status": raw["status"].astype(str) if "status" in raw else "a",
        "chance_next": num("chance_of_playing_next_round"),
    })
    players["price_change"] = players["now_cost"] - players["start_cost"]
    return players[players["position"].isin(POSITIONS)].reset_index(drop=True)


def tidy_fpl_fixtures(raw, teams):
    fixtures = pd.DataFrame({
        "gameweek": pd.to_numeric(raw["event"], errors="coerce"),
        "kickoff": pd.to_datetime(raw["kickoff_time"], utc=True, errors="coerce"),
        "HomeTeam": pd.to_numeric(raw["team_h"]).map(teams),
        "AwayTeam": pd.to_numeric(raw["team_a"]).map(teams),
        "FTHG": pd.to_numeric(raw["team_h_score"], errors="coerce"),
        "FTAG": pd.to_numeric(raw["team_a_score"], errors="coerce"),
        "finished": _flag(raw, "finished") | _flag(raw, "finished_provisional"),
    })
    return fixtures.sort_values(["kickoff", "HomeTeam"], na_position="last").reset_index(drop=True)


def _flag(raw, column):
    """A true/false FPL column read from JSON or CSV; missing columns count as false.

    `finished_provisional` turns true at the final whistle, `finished` only once bonus points are confirmed
    (often hours later), so a game counts as played when either is true.
    """
    if column not in raw:
        return pd.Series(False, index=raw.index)
    return raw[column].astype(str).str.lower().eq("true")


def gameweek_status(fixtures, events=None):
    """(last gameweek with every fixture played, earliest gameweek with a game still to play).

    Worked out from the fixtures themselves, so a run in the middle of a gameweek predicts that gameweek's
    remaining games instead of skipping to the one FPL calls "next". The API's events are only a fallback
    when there are no fixtures. Postponed games have no gameweek and are ignored here.
    """
    scheduled = fixtures.dropna(subset=["gameweek"]) if "gameweek" in fixtures else fixtures
    if len(scheduled):
        open_gws = scheduled.loc[~scheduled["finished"], "gameweek"]
        next_gw = int(open_gws.min()) if len(open_gws) else None
        played = scheduled.loc[scheduled["finished"], "gameweek"]
        finished_gw = (next_gw - 1) if next_gw else (int(played.max()) if len(played) else 0)
        return finished_gw, next_gw
    if events is not None and {"finished", "is_next"} <= set(events.columns):
        done = events.loc[events["finished"].astype(bool), "id"]
        upcoming = events.loc[events["is_next"].astype(bool), "id"]
        finished_gw = int(done.max()) if len(done) else 0
        next_gw = int(upcoming.iloc[0]) if len(upcoming) else None
        return finished_gw, next_gw
    return 0, 1


def upcoming_fixtures(fixtures, gameweek):
    """The games of `gameweek` not played yet."""
    return fixtures[(fixtures["gameweek"] == gameweek) & ~fixtures["finished"]]


def progress_label(fixtures, finished_gw, next_gw):
    """'gameweek 15', or 'gameweek 15 and 4 of 10 games of gameweek 16' in the middle of a gameweek."""
    label = f"gameweek {finished_gw}"
    if next_gw:
        games = fixtures[fixtures["gameweek"] == next_gw]
        played = int(games["finished"].sum())
        if played:
            label += f" and {played} of {len(games)} games of gameweek {next_gw}"
    return label


# ── Match results ────────────────────────────────────────────────────────────
def fixtures_to_matches(fixtures, season):
    """Played FPL fixtures in the football-data.co.uk schema (scores only: no shots, no odds)."""
    played = fixtures[fixtures["finished"] & fixtures["FTHG"].notna()].copy()
    out = pd.DataFrame({
        "HomeTeam": played["HomeTeam"], "AwayTeam": played["AwayTeam"],
        "FTHG": played["FTHG"].astype(int), "FTAG": played["FTAG"].astype(int),
        "match_date": played["kickoff"].dt.tz_convert(None).dt.normalize(),
    })
    out["season"], out["season_start_year"] = season, int(season[:4])
    out["FTR"] = np.select([out["FTHG"] > out["FTAG"], out["FTHG"] == out["FTAG"]], ["H", "D"], default="A")
    return out.reset_index(drop=True)


def add_missing_results(primary, extra):
    """Add results from `extra` that `primary` does not have yet (each pairing is played once a season)."""
    key = lambda df: df["season"] + "|" + df["HomeTeam"] + "|" + df["AwayTeam"]
    new = extra[~key(extra).isin(set(key(primary)))]
    return pd.concat([primary, new], ignore_index=True)


ODDS_COLUMNS = ["B365H", "B365D", "B365A"]


def finalise_matches(matches):
    """Sort by date, number the matches, and add empty odds columns where a source has none."""
    for col in ODDS_COLUMNS:
        if col not in matches:
            matches[col] = np.nan
    matches = matches.sort_values(["match_date", "HomeTeam"]).reset_index(drop=True)
    matches["match_id"] = np.arange(len(matches))
    return matches


def load_live_matches(season, fpl_fixtures):
    """Results so far this season: football-data.co.uk (with odds), topped up from the FPL fixture list.

    football-data.co.uk is refreshed a few times a week; the FPL fixture list is live, so any match it has
    that the CSV does not yet have is added with its score (its odds features are then left empty).
    Returns (matches, source note).
    """
    from_fpl = fixtures_to_matches(fpl_fixtures, season)
    try:
        url = MATCH_URL_TEMPLATE.format(season_code=season_code(season))
        download_cached(url, f"football_data_E0_{season_code(season)}.csv", refresh=True)
        csv = load_match_season(season)
    except Exception as exc:
        warnings.warn(f"football-data.co.uk {season} not available ({type(exc).__name__}: {exc}); "
                      "using FPL scores only (no odds).")
        return finalise_matches(from_fpl), "FPL fixture list (scores only, no odds)"
    combined = add_missing_results(csv, from_fpl)
    topped_up = len(combined) - len(csv)
    note = "football-data.co.uk" + (f" + {topped_up} newer FPL scores (no odds)" if topped_up else "")
    return finalise_matches(combined), note


def load_history_matches(seasons, loader):
    """Finished seasons from football-data.co.uk; if that site cannot be reached at all, rebuild them from the
    FPL fixture lists (2019-20 onwards, scores only) so the notebook still runs. Returns (matches, source note)."""
    try:
        matches, report = loader(seasons)
        missing = report.loc[report["status"] != "OK", "season"].tolist()
        return matches, "football-data.co.uk" + (f" (missing: {', '.join(missing)})" if missing else "")
    except RuntimeError as exc:
        warnings.warn(f"{exc} Falling back to FPL fixture lists (scores only, from {FIRST_FIXTURES_SEASON}).")
    frames = []
    for season in seasons_between(max(seasons[0], FIRST_FIXTURES_SEASON), seasons[-1]):
        teams = read_csv_cached(f"{FPL_BASE_URL}/{season}/teams.csv", f"fpl_{season}_teams.csv")
        lookup = {int(i): club_name(n) for i, n in zip(teams["id"], teams["name"])}
        raw = read_csv_cached(f"{FPL_BASE_URL}/{season}/fixtures.csv", f"fpl_{season}_fixtures.csv")
        frames.append(fixtures_to_matches(tidy_fpl_fixtures(raw, lookup), season))
    return finalise_matches(pd.concat(frames, ignore_index=True)), \
        f"FPL fixture lists {seasons_between(max(seasons[0], FIRST_FIXTURES_SEASON), seasons[-1])[0]}+ (scores only, no odds)"


def load_upcoming_odds():
    """Pre-match odds for upcoming Premier League games (football-data.co.uk fixtures.csv), or an empty frame."""
    try:
        odds = read_csv_cached(FOOTBALL_DATA_FIXTURES_URL, "football_data_fixtures.csv", refresh=True, encoding="latin-1")
    except Exception as exc:
        warnings.warn(f"Upcoming odds not available ({type(exc).__name__}: {exc}).")
        return pd.DataFrame()
    odds.columns = [str(c).strip().lstrip("﻿") for c in odds.columns]
    if "Div" not in odds:
        return pd.DataFrame()
    return odds[odds["Div"] == "E0"].reset_index(drop=True)


# ── Upcoming fixtures: pre-match features without results ───────────────────
def upcoming_match_features(played, upcoming):
    """Form, Elo and odds features for matches not yet played, from every result before them.

    Each upcoming match is appended to the played matches on its own, with a placeholder result: the
    placeholder can only affect rows after it, so the match's own features use real results only, and a
    club with two upcoming games (a double gameweek) is not influenced by an invented first result.
    """
    rows = []
    upcoming = upcoming.reset_index(drop=True)
    for i in range(len(upcoming)):
        one = upcoming.iloc[[i]].assign(FTHG=0, FTAG=0, FTR="D")
        combined = pd.concat([played, one], ignore_index=True)
        combined["match_id"] = np.arange(len(combined))
        features, _ = build_match_features(combined)
        rows.append(features.iloc[[-1]])
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True).drop(columns=["FTHG", "FTAG", "FTR"])
    return out


def attach_odds(upcoming, odds):
    """Copy B365 and over/under 2.5 odds onto upcoming fixtures by home and away club, where they exist."""
    cols = [c for c in ["B365H", "B365D", "B365A", "Avg>2.5", "Avg<2.5", "B365>2.5", "B365<2.5"] if c in odds]
    upcoming = upcoming.drop(columns=[c for c in cols if c in upcoming])
    if odds.empty or not cols:
        for col in ODDS_COLUMNS:
            upcoming[col] = np.nan
        return upcoming
    odds = odds[["HomeTeam", "AwayTeam"] + cols].drop_duplicates(["HomeTeam", "AwayTeam"], keep="last")
    upcoming = upcoming.merge(odds, on=["HomeTeam", "AwayTeam"], how="left")
    for col in cols:
        upcoming[col] = pd.to_numeric(upcoming[col], errors="coerce")
    return upcoming


# ── FPL projections during the season ───────────────────────────────────────
def rest_of_season_rate(players, finished_gw, prior_col="preseason_points", prior_weight_gws=8):
    """Points per gameweek for the rest of the season: the pre-season forecast, updated by points so far.

    rate = (pre-season points per gameweek × k + points so far) / (k + gameweeks played), with k pseudo-gameweeks
    of prior weight. Early on the forecast dominates; by mid-season the season's own record does. Players with
    no pre-season forecast (no FPL season last year) start from a modest prior: their position's 25th-percentile forecast.
    """
    prior = players[prior_col] / GAMEWEEKS
    fallback = prior.groupby(players["position"]).transform(lambda s: s.quantile(0.25))
    prior = prior.fillna(fallback).fillna(0)
    return (prior * prior_weight_gws + players["total_points"].fillna(0)) / (prior_weight_gws + finished_gw)


def availability(players):
    """Chance of playing next gameweek (0–1) from the FPL status flag and injury news."""
    chance = players["chance_next"] / 100
    default = np.where(players["status"].isin(UNAVAILABLE), 0.0, 1.0)
    return chance.fillna(pd.Series(default, index=players.index)).clip(0, 1)


def fixture_factors(fixtures, club_strength, home_boost=0.1):
    """One row per club per fixture with a difficulty factor (>1 = easier), as in models.captain_plan."""
    long = pd.concat([
        fixtures.assign(team=fixtures["HomeTeam"], opponent=fixtures["AwayTeam"], home=True),
        fixtures.assign(team=fixtures["AwayTeam"], opponent=fixtures["HomeTeam"], home=False),
    ], ignore_index=True)
    average = np.mean(list(club_strength.values()))
    weakest = min(club_strength.values())
    strength = long["opponent"].map(club_strength).fillna(weakest).clip(lower=0.1)
    long["fixture_factor"] = (average / strength) ** 0.5 * np.where(long["home"], 1 + home_boost, 1 - home_boost)
    return long


def next_gameweek_points(players, rate_col, next_fixtures, club_strength):
    """Expected points next gameweek: rate × fixture factor × availability, summed over a double gameweek.
    Clubs with no fixture (a blank gameweek) get zero."""
    long = fixture_factors(next_fixtures, club_strength)
    factor = long.groupby("team")["fixture_factor"].sum()
    opponents = long.assign(label=long["opponent"] + np.where(long["home"], " (H)", " (A)")) \
        .groupby("team")["label"].agg(", ".join)
    out = players.copy()
    out["next_opponent"] = out["team"].map(opponents).fillna("no fixture")
    out["next_gw_points"] = out[rate_col] * out["team"].map(factor).fillna(0) * availability(out)
    return out


def club_strength_now(table, previous_ppm, weight_matches=10):
    """Points per match for every club, blending this season so far with last season (promoted clubs: the
    weakest of last season), so a few early results do not swing the fixture difficulty too far."""
    weakest = min(previous_ppm.values()) if previous_ppm else 1.0
    strength = {}
    for row in table.itertuples():
        prior = previous_ppm.get(row.team, weakest)
        strength[row.team] = (prior * weight_matches + row.Points) / (weight_matches + row.MP)
    return strength
