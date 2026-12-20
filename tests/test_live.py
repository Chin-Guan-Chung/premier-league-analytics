"""Live-season helpers: season detection, source fallbacks, upcoming-fixture features and FPL projections."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pl_analytics import live
from pl_analytics.features import build_match_features


# ── Season and names ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("today, expected", [
    (date(2026, 12, 14), "2026-27"), (date(2027, 5, 20), "2026-27"),
    (date(2027, 7, 31), "2026-27"), (date(2027, 8, 1), "2027-28"),
])
def test_current_season_label(today, expected):
    assert live.current_season_label(today) == expected


def test_seasons_between_is_inclusive():
    assert live.seasons_between("2023-24", "2025-26") == ["2023-24", "2024-25", "2025-26"]


def test_fpl_club_names_map_to_match_data_names():
    assert [live.club_name(n) for n in ["Man Utd", "Spurs", "Coventry City", "Arsenal"]] == \
        ["Man United", "Tottenham", "Coventry", "Arsenal"]


# ── Fixtures, results and gameweeks ─────────────────────────────────────────
def raw_fixtures():
    """Gameweek 1 played, gameweek 2 half played, one postponed game with no gameweek."""
    return pd.DataFrame({
        "event": [1, 1, 2, 2, None],
        "kickoff_time": ["2026-08-15T14:00:00Z", "2026-08-15T16:30:00Z", "2026-08-22T14:00:00Z",
                         "2026-08-23T14:00:00Z", None],
        "team_h": [1, 3, 2, 4, 1], "team_a": [2, 4, 3, 1, 3],
        "team_h_score": [2, 0, 1, None, None], "team_a_score": [1, 0, 3, None, None],
        "finished": [True, True, True, False, False],
    })


TEAMS = {1: "Arsenal", 2: "Man United", 3: "Tottenham", 4: "Coventry"}


def test_fixtures_to_matches_keeps_played_games_only():
    fixtures = live.tidy_fpl_fixtures(raw_fixtures(), TEAMS)
    matches = live.fixtures_to_matches(fixtures, "2026-27")
    assert len(matches) == 3
    assert list(matches["FTR"]) == ["H", "D", "A"]
    assert matches["match_date"].dt.tz is None


def test_gameweek_status_from_fixtures():
    fixtures = live.tidy_fpl_fixtures(raw_fixtures(), TEAMS)
    assert live.gameweek_status(fixtures) == (1, 2)


def test_gameweek_status_falls_back_to_the_api_events():
    events = pd.DataFrame({"id": [1, 2, 3], "finished": [True, True, False], "is_next": [False, False, True]})
    assert live.gameweek_status(pd.DataFrame(), events) == (2, 3)


def mid_gameweek_fixtures():
    """Gameweek 1 played; gameweek 2 half played, with one game at full time but bonus not yet confirmed."""
    return pd.DataFrame({
        "id": range(1, 5), "event": [1, 1, 2, 2],
        "kickoff_time": ["2026-08-15T14:00:00Z", "2026-08-15T16:30:00Z", "2026-08-22T14:00:00Z", "2026-08-23T14:00:00Z"],
        "team_h": [1, 2, 1, 3], "team_a": [2, 3, 3, 2],
        "team_h_score": [2, 1, 1, None], "team_a_score": [0, 1, 1, None],
        "finished": [True, True, False, False], "finished_provisional": [True, True, True, False],
    })


def test_a_game_at_full_time_counts_as_played():
    fixtures = live.tidy_fpl_fixtures(mid_gameweek_fixtures(), TEAMS)
    assert fixtures["finished"].tolist() == [True, True, True, False]


def test_mid_gameweek_run_predicts_the_rest_of_that_gameweek():
    fixtures = live.tidy_fpl_fixtures(mid_gameweek_fixtures(), TEAMS)
    events = pd.DataFrame({"id": [1, 2, 3], "finished": [True, False, False], "is_next": [False, False, True]})
    assert live.gameweek_status(fixtures, events) == (1, 2)  # not the API's "next" gameweek, 3
    left = live.upcoming_fixtures(fixtures, 2)
    assert len(left) == 1 and left.iloc[0]["HomeTeam"] == TEAMS[3]
    assert live.progress_label(fixtures, 1, 2) == "gameweek 1 and 1 of 2 games of gameweek 2"
    assert live.progress_label(fixtures, 1, None) == "gameweek 1"


def test_newer_fpl_scores_top_up_the_results_csv():
    fixtures = live.tidy_fpl_fixtures(raw_fixtures(), TEAMS)
    from_fpl = live.fixtures_to_matches(fixtures, "2026-27")
    csv = from_fpl.iloc[:2].assign(B365H=2.0)              # the CSV is one result behind
    combined = live.add_missing_results(csv, from_fpl)
    assert len(combined) == 3
    assert combined["B365H"].notna().sum() == 2            # odds kept where the CSV had them


def test_finalise_matches_adds_empty_odds_and_ids():
    matches = live.finalise_matches(live.fixtures_to_matches(live.tidy_fpl_fixtures(raw_fixtures(), TEAMS), "2026-27"))
    assert {"B365H", "B365D", "B365A"} <= set(matches.columns)
    assert list(matches["match_id"]) == [0, 1, 2]


# ── Upcoming fixtures: no leakage ───────────────────────────────────────────
def played_matches():
    rows = [("A", "B", 3, 0), ("C", "D", 1, 1), ("A", "C", 0, 2), ("B", "D", 2, 1)]
    df = pd.DataFrame(rows, columns=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df["match_date"] = pd.Timestamp("2026-08-15") + pd.to_timedelta(np.arange(len(df)), unit="D")
    df["season"], df["season_start_year"] = "2026-27", 2026
    df["FTR"] = np.select([df["FTHG"] > df["FTAG"], df["FTHG"] == df["FTAG"]], ["H", "D"], default="A")
    return live.finalise_matches(df)


def upcoming(rows):
    df = pd.DataFrame(rows, columns=["HomeTeam", "AwayTeam"])
    df["match_date"] = pd.Timestamp("2026-09-01") + pd.to_timedelta(np.arange(len(df)), unit="D")
    df["season"], df["season_start_year"] = "2026-27", 2026
    return live.attach_odds(df, pd.DataFrame())


def test_upcoming_features_match_the_played_history():
    played = played_matches()
    features = live.upcoming_match_features(played, upcoming([("A", "D")]))
    _, elo = build_match_features(played)
    row = features.iloc[0]
    assert row["home_elo"] == pytest.approx(elo["A"]) and row["away_elo"] == pytest.approx(elo["D"])
    assert row["home_matches_played_before"] == 2
    assert "FTR" not in features


def test_double_gameweek_second_game_ignores_the_first_placeholder():
    played = played_matches()
    both = live.upcoming_match_features(played, upcoming([("A", "B"), ("A", "D")]))
    alone = live.upcoming_match_features(played, upcoming([("A", "D")]))
    assert both.iloc[1]["home_elo"] == pytest.approx(alone.iloc[0]["home_elo"])
    assert both.iloc[1]["home_matches_played_before"] == alone.iloc[0]["home_matches_played_before"]


def test_attach_odds_matches_on_both_clubs():
    odds = pd.DataFrame({"HomeTeam": ["A"], "AwayTeam": ["D"], "B365H": [1.5], "B365D": [4.0], "B365A": [6.0]})
    out = live.attach_odds(upcoming([("A", "D"), ("B", "C")]), odds)
    assert out.loc[0, "B365H"] == 1.5 and np.isnan(out.loc[1, "B365H"])


# ── FPL projections ─────────────────────────────────────────────────────────
def fpl_players():
    return pd.DataFrame({
        "player": ["Keeper", "Star", "Newcomer", "Injured"],
        "position": ["GK", "MID", "MID", "MID"],
        "team": ["A", "A", "B", "B"],
        "preseason_points": [114.0, 228.0, np.nan, 190.0],
        "total_points": [30, 80, 40, 10],
        "status": ["a", "a", "a", "i"],
        "chance_next": [np.nan, np.nan, 75.0, np.nan],
    })


def test_rest_of_season_rate_blends_forecast_and_form():
    players = fpl_players()
    rate = live.rest_of_season_rate(players.assign(total_points=0), finished_gw=0)
    assert rate[1] == pytest.approx(228 / 38)                       # no games yet → the forecast
    later = live.rest_of_season_rate(players, finished_gw=10, prior_weight_gws=8)
    assert later[1] == pytest.approx((228 / 38 * 8 + 80) / 18)
    assert later.notna().all()                                       # the newcomer gets a positional prior


def test_availability_uses_injury_news_then_status():
    assert list(live.availability(fpl_players())) == [1.0, 1.0, 0.75, 0.0]


def test_next_gameweek_points_handles_double_and_blank_gameweeks():
    players = fpl_players().assign(rate=5.0)
    fixtures = pd.DataFrame({"HomeTeam": ["A", "C"], "AwayTeam": ["C", "A"]})  # A plays twice, B not at all
    strength = {"A": 2.0, "B": 1.0, "C": 1.0}
    out = live.next_gameweek_points(players, "rate", fixtures, strength)
    assert out.loc[0, "next_gw_points"] > 5.0                        # two games
    assert out.loc[2, "next_gw_points"] == 0 and out.loc[2, "next_opponent"] == "no fixture"
    assert "C (H)" in out.loc[0, "next_opponent"] and "C (A)" in out.loc[0, "next_opponent"]


def test_club_strength_blends_last_season_with_this_season():
    table = pd.DataFrame({"team": ["A", "Promoted"], "MP": [10, 10], "Points": [30, 10]})
    strength = live.club_strength_now(table, {"A": 2.0, "B": 1.0}, weight_matches=10)
    assert strength["A"] == pytest.approx((2.0 * 10 + 30) / 20)
    assert strength["Promoted"] == pytest.approx((1.0 * 10 + 10) / 20)   # starts from last season's weakest


# ── Deductions, availability and the FPL forecast tracker ───────────────────
def test_points_deductions_are_read_for_the_season(tmp_path):
    path = tmp_path / "deductions.csv"
    path.write_text("# comment\nseason,team,points,reason\n2026-27,Everton,4,PSR\n2026-27,Everton,2,PSR\n"
                    "2025-26,Forest,4,PSR\n")
    assert live.load_points_deductions("2026-27", path) == {"Everton": 6}
    assert live.load_points_deductions("2026-27", tmp_path / "missing.csv") == {}


def test_apply_deductions_reranks_the_table():
    table = pd.DataFrame({"Position": [1, 2], "team": ["A", "B"], "Points": [10, 8], "GD": [3, 1], "GF": [9, 5]})
    out = live.apply_deductions(table, {"A": 4})
    assert out["team"].tolist() == ["B", "A"] and out["Points"].tolist() == [8, 6]
    assert out["Deducted"].tolist() == [0, 4] and out["Position"].tolist() == [1, 2]


def availability_players():
    return pd.DataFrame({
        "player_id": range(6), "web_name": list("abcdef"), "team": ["A"] * 3 + ["B"] * 3,
        "position": ["FWD", "MID", "DEF", "FWD", "MID", "DEF"],
        "expected_goals": [8.0, 2.0, 0.5, 4.0, 4.0, 0.5], "expected_assists": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "minutes": [900, 900, 900, 900, 900, 900],
        "status": ["i", "a", "a", "a", "a", "a"], "chance_next": [0, None, None, None, None, None],
        "total_points": [60, 30, 20, 40, 40, 20],
    })


def test_club_availability_weights_by_importance():
    avail = live.club_availability(availability_players())
    assert avail.loc["A", "attack"] == pytest.approx(0.2)   # the 8 xG striker is out
    assert avail.loc["B", "attack"] == 1.0 and avail.loc["A", "defence"] == 1.0


def test_adjust_goal_rates_for_missing_players():
    avail = pd.DataFrame({"attack": {"A": 0.6, "B": 1.0}, "defence": {"A": 1.0, "B": 0.8}})
    fixtures = pd.DataFrame({"HomeTeam": ["A"], "AwayTeam": ["B"]})
    rates = live.adjust_goal_rates(fixtures, [[1.5, 1.0]], avail, weight=0.5)
    assert rates[0, 0] == pytest.approx(1.5 * 0.8 * 1.1) and rates[0, 1] == pytest.approx(1.0)


def test_fpl_forecasts_are_recorded_scored_and_summarised():
    players = availability_players().assign(next_gw_points=[0.0, 5.0, 3.0, 6.0, 4.0, 2.0])
    history = live.record_fpl_forecasts(pd.DataFrame(columns=live.FORECAST_COLUMNS), players, "2026-27", 11,
                                        "2026-11-01", finished_gw=10, top=4)
    assert len(history) == 4 and history["actual"].isna().all()
    assert history.set_index("web_name").loc["d", "baseline"] == 4.0
    again = live.record_fpl_forecasts(history, players, "2026-27", 11, "2026-11-02", finished_gw=10, top=4)
    assert len(again) == 4 and (again["run_date"] == "2026-11-02").all()     # the latest snapshot wins

    later = players.assign(total_points=players["total_points"] + [0, 2, 6, 12, 1, 0])
    scored = live.score_fpl_forecasts(again, later, "2026-27", finished_gw=11)
    assert scored.set_index("web_name").loc["d", "actual"] == 12
    accuracy = live.fpl_forecast_accuracy(scored)
    row = accuracy.iloc[0]
    assert row["gameweek"] == 11 and row["captain"] == "d" and row["captain_points"] == 12
    assert row["best_points"] == 12
    assert live.fpl_forecast_accuracy(history).empty
