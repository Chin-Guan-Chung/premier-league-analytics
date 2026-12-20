"""Personal FPL assistant: free transfers, line-up rules, transfer suggestions and the briefing."""
import pandas as pd
import pytest

from pl_analytics import fpl_team


def make_players():
    """20 players across 7 clubs: the 15 picked (elements 1-15) and 5 others to buy."""
    rows = [
        # element, web_name, position, team, now_cost, next_gw, horizon, status
        (1, "Keeper1", "GK", "A", 5.0, 4.0, 18, "a"), (2, "Keeper2", "GK", "B", 4.0, 3.0, 14, "a"),
        (3, "Def1", "DEF", "A", 6.0, 5.0, 22, "a"), (4, "Def2", "DEF", "B", 5.0, 4.5, 20, "a"),
        (5, "Def3", "DEF", "C", 4.5, 3.5, 16, "a"), (6, "Def4", "DEF", "D", 4.5, 3.0, 13, "a"),
        (7, "Def5", "DEF", "E", 4.0, 1.0, 5, "a"),
        (8, "Mid1", "MID", "A", 12.0, 8.0, 36, "a"), (9, "Mid2", "MID", "C", 8.0, 6.0, 27, "a"),
        (10, "Mid3", "MID", "D", 7.0, 5.0, 23, "a"), (11, "Mid4", "MID", "E", 6.0, 2.5, 12, "a"),
        (12, "Mid5", "MID", "F", 5.0, 0.0, 0, "i"),
        (13, "Fwd1", "FWD", "B", 10.0, 7.5, 33, "a"), (14, "Fwd2", "FWD", "F", 7.0, 4.0, 19, "a"),
        (15, "Fwd3", "FWD", "G", 5.5, 2.0, 9, "a"),
        (16, "BuyMid", "MID", "G", 5.5, 4.0, 20, "a"), (17, "PricyMid", "MID", "G", 13.5, 9.0, 45, "a"),
        (18, "InjuredMid", "MID", "G", 5.0, 0.0, 30, "i"), (19, "ClubAMid", "MID", "A", 5.0, 5.0, 26, "a"),
        (20, "BuyDef", "DEF", "G", 4.0, 3.0, 15, "a"),
    ]
    players = pd.DataFrame(rows, columns=["element", "web_name", "position", "team", "now_cost", "next_gw_points",
                                          "horizon_points", "status"])
    players["chance_next"] = players["status"].map({"a": None, "i": 0.0})
    players["next_opponent"] = "X (H)"
    return players


def raw_team():
    picks = [{"element": e, "position": e, "multiplier": 1, "is_captain": False, "is_vice_captain": False}
             for e in range(1, 16)]
    return {"entry": {"name": "My XI", "last_deadline_bank": 5},
            "picks": {"picks": picks, "entry_history": {"bank": 10}}, "history": {}}


def test_free_transfers_roll_over_and_cap_at_five():
    history = {"current": [{"event": gw, "event_transfers": 0} for gw in range(1, 12)], "chips": []}
    assert fpl_team.free_transfers(history, 2) == 1
    assert fpl_team.free_transfers(history, 4) == 3
    assert fpl_team.free_transfers(history, 12) == 5


def test_free_transfers_after_transfers_and_a_wildcard():
    history = {"current": [{"event": 2, "event_transfers": 0}, {"event": 3, "event_transfers": 3},
                           {"event": 4, "event_transfers": 6}, {"event": 5, "event_transfers": 1}],
               "chips": [{"name": "wildcard", "event": 4}]}
    # GW2: 1 left → 2 for GW3; GW3: 3 made (one hit) → 0 → 1 for GW4; wildcard keeps 1 → 2 for GW5; 1 made → 1+1
    assert fpl_team.free_transfers(history, 6) == 2


def test_squad_and_bank_from_the_api():
    squad = fpl_team.my_squad(raw_team(), make_players())
    assert len(squad) == 15 and squad["position"].notna().all()
    assert fpl_team.bank(raw_team()) == 1.0


def test_best_lineup_keeps_formation_rules():
    lineup = fpl_team.best_lineup(fpl_team.my_squad(raw_team(), make_players()))
    starters = lineup[lineup["role"] != "Bench"]
    counts = starters["position"].value_counts()
    assert len(starters) == 11 and counts["GK"] == 1
    assert 3 <= counts["DEF"] <= 5 and 2 <= counts["MID"] <= 5 and 1 <= counts["FWD"] <= 3
    assert lineup.iloc[0]["role"] == "Captain" and lineup.iloc[0]["web_name"] == "Mid1"
    assert lineup.iloc[1]["web_name"] == "Fwd1"
    bench = lineup[lineup["role"] == "Bench"].sort_values("bench_order")
    assert bench.iloc[0]["position"] == "GK" and len(bench) == 4


def test_suggest_transfers_respects_budget_clubs_and_injuries():
    players = make_players()
    squad = fpl_team.my_squad(raw_team(), players)
    moves, new_squad, money = fpl_team.suggest_transfers(squad, players, money=1.0, free=1)
    assert len(moves) == 2
    move = moves.iloc[0]
    # Injured Mid5 (0 points, £5.0m) goes; PricyMid is too dear, InjuredMid is out, ClubAMid would be a 4th from A
    assert move["Out"] == "Mid5" and move["In"] == "BuyMid" and move["Hit"] == 0
    # Then one hit, worth it: Def5 → BuyDef gains 10 points
    assert moves.iloc[1][["Out", "In", "Hit"]].tolist() == ["Def5", "BuyDef", 4]
    assert money == pytest.approx(0.5)
    assert "BuyMid" in set(new_squad["web_name"]) and "Mid5" not in set(new_squad["web_name"])


def test_a_hit_needs_to_beat_four_points():
    players = make_players()
    squad = fpl_team.my_squad(raw_team(), players)
    moves, _, _ = fpl_team.suggest_transfers(squad, players, money=1.0, free=0)
    assert len(moves) == 1 and moves.iloc[0]["Hit"] == 4      # +20 points is worth a hit, but only one
    players.loc[players["web_name"] == "BuyMid", "horizon_points"] = 3.0
    players.loc[players["web_name"] == "BuyDef", "horizon_points"] = 5.0
    moves, _, _ = fpl_team.suggest_transfers(fpl_team.my_squad(raw_team(), players), players, money=1.0, free=0)
    assert moves.empty


def test_briefing_mentions_the_moves_and_captain():
    players = make_players()
    squad = fpl_team.my_squad(raw_team(), players)
    moves, new_squad, money = fpl_team.suggest_transfers(squad, players, money=1.0, free=1)
    text = fpl_team.briefing_markdown("My XI", 17, fpl_team.best_lineup(new_squad), moves, 1, money, 5)
    assert "gameweek 17" in text and "Mid5 (F) → **BuyMid** (G)" in text and "**Captain:** Mid1" in text
    assert "Bench:" in text
