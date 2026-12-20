"""Final-table projection: features for future fixtures, the Monte Carlo season and its summaries."""
import numpy as np
import pandas as pd
import pytest

from pl_analytics import live, simulation
from pl_analytics.features import FORM_FEATURES, ELO_FEATURES, league_table


def make_history():
    """Two seasons: four clubs in the first, B relegated and E promoted for the second (partly played)."""
    rows = [
        ("2025-26", "A", "B", 2, 0), ("2025-26", "C", "D", 1, 1), ("2025-26", "A", "C", 0, 1),
        ("2025-26", "B", "D", 3, 2), ("2025-26", "D", "A", 0, 4), ("2025-26", "C", "B", 2, 2),
        ("2026-27", "A", "E", 1, 0), ("2026-27", "C", "D", 0, 2), ("2026-27", "E", "C", 2, 2),
        ("2026-27", "D", "A", 1, 1),
    ]
    df = pd.DataFrame(rows, columns=["season", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df["season_start_year"] = df["season"].str[:4].astype(int)
    df["match_date"] = pd.Timestamp("2025-08-16") + pd.to_timedelta(np.arange(len(df)) * 7, unit="D")
    df.loc[df["season"] == "2026-27", "match_date"] += pd.Timedelta(days=300)
    df["FTR"] = np.select([df["FTHG"] > df["FTAG"], df["FTHG"] == df["FTAG"]], ["H", "D"], default="A")
    return live.finalise_matches(df)


FEATURES = FORM_FEATURES + ELO_FEATURES


def test_fixture_features_match_the_one_by_one_method():
    history = make_history()
    upcoming = pd.DataFrame({"HomeTeam": ["A", "E"], "AwayTeam": ["C", "D"]})
    fast = simulation.fixture_features(history, upcoming)
    slow_input = upcoming.assign(match_date=history["match_date"].max() + pd.Timedelta(days=7),
                                 season="2026-27", season_start_year=2026)
    slow = live.upcoming_match_features(history, live.attach_odds(slow_input, pd.DataFrame()))
    pd.testing.assert_frame_equal(fast[FEATURES].astype(float), slow[FEATURES].astype(float), check_dtype=False)


def test_club_without_history_gets_the_season_floor_rating():
    history = make_history()
    features = simulation.fixture_features(history, pd.DataFrame({"HomeTeam": ["New"], "AwayTeam": ["A"]}))
    _, ratings = simulation.club_states(history)
    season_clubs = {"A", "C", "D", "E"}
    assert features.loc[0, "home_elo"] == pytest.approx(min(ratings[c] for c in season_clubs))
    assert features.loc[0, "home_matches_played_before"] == 0
    assert np.isnan(features.loc[0, "home_form_points_5"])


def played_and_remaining():
    played = make_history()
    played = played[played["season"] == "2026-27"]
    remaining = pd.DataFrame({"HomeTeam": ["C", "A", "E", "D"], "AwayTeam": ["A", "D", "D", "E"]})
    return played, remaining


def test_no_remaining_games_reproduces_the_table():
    played, _ = played_and_remaining()
    empty = pd.DataFrame(columns=["HomeTeam", "AwayTeam"])
    clubs, positions, points = simulation.simulate_final_tables(played, empty, [], [], n_sims=50)
    table = league_table(played)
    assert positions[clubs.index(table.loc[0, "team"]), 0] == 1
    assert (points == points[:, [0]]).all()                          # every run is identical


def test_probabilities_add_up():
    played, remaining = played_and_remaining()
    clubs, positions, points = simulation.simulate_final_tables(played, remaining, [1.4] * 4, [1.1] * 4, n_sims=500)
    matrix = simulation.position_probabilities(clubs, positions)
    assert np.allclose(matrix.sum(axis=1), 1) and np.allclose(matrix.sum(axis=0), 1)
    summary = simulation.summarise_simulations(clubs, positions, points, played, top=2, relegated=1)
    assert summary["p_title"].sum() == pytest.approx(1)
    assert summary["p_relegation"].sum() == pytest.approx(1)
    assert summary["p_top2"].sum() == pytest.approx(2)


def test_points_stay_within_what_is_possible():
    played, remaining = played_and_remaining()
    clubs, _, points = simulation.simulate_final_tables(played, remaining, [1.4] * 4, [1.1] * 4, n_sims=500)
    now = league_table(played).set_index("team")["Points"]
    games_left = pd.concat([remaining["HomeTeam"], remaining["AwayTeam"]]).value_counts()
    for i, club in enumerate(clubs):
        assert points[i].min() >= now.get(club, 0)
        assert points[i].max() <= now.get(club, 0) + 3 * games_left.get(club, 0)


def test_a_dominant_club_almost_always_wins():
    played, remaining = played_and_remaining()
    home = np.where(remaining["HomeTeam"] == "D", 6.0, 0.2)
    away = np.where(remaining["AwayTeam"] == "D", 6.0, 0.2)
    clubs, positions, points = simulation.simulate_final_tables(played, remaining, home, away, n_sims=500)
    summary = simulation.summarise_simulations(clubs, positions, points, played).set_index("team")
    assert summary.loc["D", "p_title"] > 0.95


def test_same_seed_same_result():
    played, remaining = played_and_remaining()
    a = simulation.simulate_final_tables(played, remaining, [1.3] * 4, [1.0] * 4, n_sims=200, seed=7)
    b = simulation.simulate_final_tables(played, remaining, [1.3] * 4, [1.0] * 4, n_sims=200, seed=7)
    assert (a[1] == b[1]).all() and (a[2] == b[2]).all()


# ── Dixon-Coles and deductions ───────────────────────────────────────────────
def test_score_matrix_without_rho_is_independent_poisson():
    from scipy.stats import poisson
    m = simulation.score_matrix([1.4], [1.1])[0]
    assert m.sum() == pytest.approx(1.0)
    assert m[2, 1] == pytest.approx(poisson.pmf(2, 1.4) * poisson.pmf(1, 1.1), rel=1e-3)


def test_negative_rho_adds_draws():
    _, draw_plain, _ = simulation.outcome_probabilities([1.3], [1.1])
    _, draw_dc, _ = simulation.outcome_probabilities([1.3], [1.1], rho=-0.1)
    assert draw_dc[0] > draw_plain[0]
    home, draw, away = simulation.outcome_probabilities([1.3, 2.0], [1.1, 0.5], rho=-0.1)
    assert np.allclose(home + draw + away, 1)


def test_fit_rho_recovers_a_draw_heavy_sample():
    rng = np.random.default_rng(0)
    n = 20_000
    lh, la = np.full(n, 1.3), np.full(n, 1.1)
    h, a = simulation.draw_scores(lh, la, 1, rng, rho=-0.12)
    rho = simulation.fit_rho(h[:, 0], a[:, 0], lh, la)
    assert -0.18 < rho < -0.06


def test_dixon_coles_simulation_matches_its_draw_rate():
    rng = np.random.default_rng(1)
    h, a = simulation.draw_scores(np.full(50, 1.2), np.full(50, 1.0), 4_000, rng, rho=-0.1)
    _, draw, _ = simulation.outcome_probabilities([1.2], [1.0], rho=-0.1)
    assert (h == a).mean() == pytest.approx(draw[0], abs=0.01)


def test_deductions_lower_points_and_change_the_order():
    played = pd.DataFrame({"HomeTeam": ["A", "C"], "AwayTeam": ["B", "D"], "FTHG": [1, 1], "FTAG": [0, 0],
                           "FTR": ["H", "H"]})
    remaining = pd.DataFrame({"HomeTeam": [], "AwayTeam": []})
    clubs, positions, points = simulation.simulate_final_tables(played, remaining, [], [], n_sims=10,
                                                                deductions={"A": 6})
    summary = simulation.summarise_simulations(clubs, positions, points, played, deductions={"A": 6})
    a = summary.set_index("team").loc["A"]
    assert a["points_now"] == -3 and a["expected_points"] == -3 and a["projected_position"] == 4
