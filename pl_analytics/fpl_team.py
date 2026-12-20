"""Personal FPL assistant: read a manager's team from the official FPL API and suggest the week's moves.

Set the team ID (the number in the address of your FPL "Points" page, fantasy.premierleague.com/entry/<ID>/...)
as the FPL_TEAM_ID environment variable, or as a repository variable for the scheduled workflow.

Limits of the public API: it shows the team as of the last deadline (transfers made since are not visible), and
not the price each player was bought at, so selling prices are taken as today's price (in the game a rise is
only half kept, so the real bank can be slightly lower).
"""
import numpy as np
import pandas as pd

from .live import FPL_API_URL, UNAVAILABLE, availability, fixture_factors, read_json_cached

MAX_FREE_TRANSFERS = 5
HIT_COST = 4                                   # points for each transfer beyond the free ones
SQUAD_LIMITS = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}   # starting XI min, max
MAX_PER_CLUB = 3


# ── Loading ──────────────────────────────────────────────────────────────────
def load_my_team(team_id, gameweek):
    """Raw manager data: entry (name, bank), picks for `gameweek` and the season history (transfers, chips)."""
    team_id = int(team_id)
    entry = read_json_cached(f"{FPL_API_URL}/entry/{team_id}/", f"fpl_entry_{team_id}.json")
    picks = read_json_cached(f"{FPL_API_URL}/entry/{team_id}/event/{gameweek}/picks/",
                             f"fpl_entry_{team_id}_gw{gameweek}_picks.json")
    history = read_json_cached(f"{FPL_API_URL}/entry/{team_id}/history/", f"fpl_entry_{team_id}_history.json")
    return {"entry": entry, "picks": picks, "history": history}


def free_transfers(history, next_gameweek):
    """Free transfers available for `next_gameweek`, replayed from the season's transfers and chips.

    One free transfer a gameweek from gameweek 2, unused ones roll over up to five; a wildcard or free hit
    keeps the count as it was. Gameweek 1 transfers are unlimited, so they are not counted.
    """
    chip_weeks = {c["event"] for c in history.get("chips", []) if c.get("name") in ("wildcard", "freehit")}
    made = {h["event"]: h.get("event_transfers", 0) for h in history.get("current", [])}
    available = 1
    for gw in range(2, next_gameweek):
        if gw not in chip_weeks:
            available = max(available - made.get(gw, 0), 0)
        available = min(available + 1, MAX_FREE_TRANSFERS)
    return available


def my_squad(raw_team, players):
    """The 15 players picked, with everything the live notebook knows about them."""
    picks = pd.DataFrame(raw_team["picks"]["picks"]).rename(columns={"position": "position_pick"})
    squad = picks.merge(players, on="element", how="left")
    squad["sell_price"] = squad["now_cost"]
    return squad.sort_values("position_pick").reset_index(drop=True)


def bank(raw_team):
    """Money in the bank (£m) at the last deadline."""
    history = raw_team["picks"].get("entry_history") or {}
    value = history.get("bank", raw_team["entry"].get("last_deadline_bank", 0))
    return (value or 0) / 10


# ── Projections over the next few gameweeks ─────────────────────────────────
def horizon_points(players, rate_col, fixtures, club_strength, gameweeks):
    """Expected points over `gameweeks`: rate × fixture difficulty, summed (double gameweeks count twice).
    Injury news only applies to the first of them; after that every player is assumed fit."""
    total = pd.Series(0.0, index=players.index)
    for i, gw in enumerate(gameweeks):
        games = fixtures[(fixtures["gameweek"] == gw) & ~fixtures["finished"]]
        if not len(games):
            continue
        factor = fixture_factors(games, club_strength).groupby("team")["fixture_factor"].sum()
        points = players[rate_col] * players["team"].map(factor).fillna(0)
        total += points * (availability(players) if i == 0 else np.where(players["status"] == "u", 0, 1))
    return total


# ── Line-up ──────────────────────────────────────────────────────────────────
def best_lineup(squad, col="next_gw_points"):
    """Starting XI, captain, vice-captain and bench order from the 15 players.

    The best goalkeeper starts; outfield places are filled with each position's minimum first, then the best
    remaining players within the maximums (3-5 DEF, 2-5 MID, 1-3 FWD). Captain and vice: the two best outfield
    starters. Bench: the spare goalkeeper, then outfield players best first.
    """
    squad = squad.copy()
    squad["start"] = False
    keepers = squad[squad["position"] == "GK"].sort_values(col, ascending=False)
    squad.loc[keepers.index[:1], "start"] = True
    outfield = squad[squad["position"] != "GK"].sort_values(col, ascending=False)
    counts = {p: 0 for p in ("DEF", "MID", "FWD")}
    for idx, row in outfield.iterrows():                       # minimums first
        if counts[row["position"]] < SQUAD_LIMITS[row["position"]][0]:
            squad.loc[idx, "start"] = True
            counts[row["position"]] += 1
    for idx, row in outfield.iterrows():                       # then the best of the rest
        if squad["start"].sum() >= 11:
            break
        if not squad.loc[idx, "start"] and counts[row["position"]] < SQUAD_LIMITS[row["position"]][1]:
            squad.loc[idx, "start"] = True
            counts[row["position"]] += 1
    starters = squad[squad["start"] & (squad["position"] != "GK")].sort_values(col, ascending=False)
    squad["role"] = np.where(squad["start"], "Starter", "Bench")
    squad.loc[starters.index[:1], "role"] = "Captain"
    squad.loc[starters.index[1:2], "role"] = "Vice-captain"
    bench = squad[~squad["start"]]
    bench_order = list(bench[bench["position"] == "GK"].index) + \
        list(bench[bench["position"] != "GK"].sort_values(col, ascending=False).index)
    squad["bench_order"] = pd.Series({idx: i + 1 for i, idx in enumerate(bench_order)})
    order = {"Captain": 0, "Vice-captain": 1, "Starter": 2, "Bench": 3}
    return squad.assign(_o=squad["role"].map(order)).sort_values(["_o", "bench_order", col], ascending=[True, True, False]) \
        .drop(columns="_o").reset_index(drop=True)


# ── Transfers ────────────────────────────────────────────────────────────────
def suggest_transfers(squad, players, money, free, col="horizon_points", max_transfers=3, margin=0.5):
    """Greedy transfer plan: repeatedly make the single swap with the biggest gain in `col`.

    A swap must keep the position, the budget (bank + selling price) and at most three players per club, and
    bring in someone available. Free transfers are used when they gain more than `margin` points; one more
    is suggested only if it gains more than the four-point hit plus `margin`. Returns a DataFrame of moves.
    """
    squad = squad.copy()
    pool = players[~players["element"].isin(squad["element"]) & ~players["status"].isin(UNAVAILABLE)
                   & (availability(players) >= 0.75)]
    moves = []
    for n in range(min(max_transfers, free + 1)):            # the free transfers, plus at most one hit
        cost = 0 if n < free else HIT_COST
        clubs = squad["team"].value_counts()
        best = None
        for idx, out in squad.iterrows():
            budget = money + out["sell_price"]
            candidates = pool[(pool["position"] == out["position"]) & (pool["now_cost"] <= budget + 1e-9)]
            full = clubs[clubs >= MAX_PER_CLUB].index.difference([out["team"]])
            candidates = candidates[~candidates["team"].isin(full)]
            if not len(candidates):
                continue
            incoming = candidates.loc[candidates[col].idxmax()]
            gain = incoming[col] - out[col]
            if best is None or gain > best[0]:
                best = (gain, idx, incoming)
        if best is None or best[0] <= cost + margin:
            break
        gain, idx, incoming = best
        out = squad.loc[idx]
        moves.append({"Out": out["web_name"], "Out club": out["team"], "In": incoming["web_name"],
                      "In club": incoming["team"], "Position": out["position"],
                      "Price in": incoming["now_cost"], "Price out": out["sell_price"],
                      "Gain (points)": round(float(gain), 1), "Hit": cost})
        money += out["sell_price"] - incoming["now_cost"]
        new_row = incoming.copy()
        new_row["sell_price"] = incoming["now_cost"]
        for key in ("multiplier", "is_captain", "is_vice_captain", "position_pick"):
            if key in squad:
                new_row[key] = squad.loc[idx, key]
        squad.loc[idx, new_row.index.intersection(squad.columns)] = new_row[new_row.index.intersection(squad.columns)]
        pool = pool[pool["element"] != incoming["element"]]
    return pd.DataFrame(moves, columns=["Out", "Out club", "In", "In club", "Position", "Price in", "Price out",
                                        "Gain (points)", "Hit"]), squad, money


# ── Briefing ─────────────────────────────────────────────────────────────────
def briefing_markdown(team_name, gameweek, lineup, moves, free, money, horizon, col="next_gw_points"):
    """The week's advice as Markdown: transfers, captain, starting XI and bench order."""
    captain = lineup[lineup["role"] == "Captain"].iloc[0]
    vice = lineup[lineup["role"] == "Vice-captain"].iloc[0]
    lines = [f"## {team_name}: gameweek {gameweek} briefing", "",
             f"Free transfers: {free} · bank £{money:.1f}m · transfers judged on the next {horizon} gameweeks", ""]
    if len(moves):
        lines += ["**Transfers**", ""]
        for m in moves.itertuples():
            hit = f", costs a {m.Hit}-point hit" if m.Hit else ""
            lines.append(f"* {m.Out} ({m._2}) → **{m.In}** ({m._4}), £{m._6:.1f}m: +{m._8:.1f} points{hit}")
    else:
        lines += ["**Transfers:** none worth making this week; roll the free transfer."]
    lines += ["", f"**Captain:** {captain['web_name']} ({captain['team']}, v {captain['next_opponent']}, "
              f"{captain[col]:.1f} expected points) · **vice:** {vice['web_name']}", ""]
    starters = lineup[lineup["role"] != "Bench"]
    by_pos = [", ".join(starters.loc[starters["position"] == p, "web_name"]) for p in ("GK", "DEF", "MID", "FWD")]
    counts = starters["position"].value_counts()
    lines += [f"**Starting XI ({counts.get('DEF', 0)}-{counts.get('MID', 0)}-{counts.get('FWD', 0)}):** "
              + " · ".join(by_pos), ""]
    bench = lineup[lineup["role"] == "Bench"].sort_values("bench_order")
    lines += ["**Bench:** " + ", ".join(f"{i}. {n}" for i, n in zip(bench["bench_order"].astype(int), bench["web_name"])), "",
              "_Based on the team at the last deadline; selling prices taken as today's prices._"]
    return "\n".join(lines)
