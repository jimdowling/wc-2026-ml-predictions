"""
World Cup 2026 — Monte-Carlo Tournament Simulator  (Hopsworks Streamlit app)
═════════════════════════════════════════════════════════════════════════════
Batch-inference app that:
  1. Downloads the trained model  wc2026_match_result_xgb  from the model registry.
  2. Reads the  wc2026_schedule  feature group (group fixtures + knockout bracket slots)
     and the latest per-team Elo / FIFA ratings from  wc2026_qualified_teams_match_ratings.
  3. For every fixture, builds the model's pre-match feature vector and predicts
     P(win) / P(draw) / P(loss) from the listed team's perspective.
  4. Runs an N-iteration Monte-Carlo rollout of the whole tournament
     (group stage → 8 best third-placed teams → Round of 32 → … → Final).
  5. Renders the 12 group tables (qualification probabilities) and, beneath them,
     the knockout bracket as a classic left-/right-hand draw diagram.

The heavy logic lives in plain functions so it can be unit-tested outside Streamlit;
all Streamlit calls live inside `main()`.
"""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import hopsworks

# ── Model / feature-store identifiers ──────────────────────────────────────────
MODEL_NAME    = "wc2026_match_result_xgb"
SCHEDULE_FG   = "wc2026_schedule"
RATINGS_FG    = "wc2026_qualified_teams_match_ratings"

# Exact feature order the model was trained on
MODEL_FEATURES = [
    "home_elo_pre_match", "away_elo_pre_match",
    "home_fifa_rank_pre_match", "home_fifa_points_pre_match",
    "away_fifa_rank_pre_match", "away_fifa_points_pre_match",
    "qualified_team_elo_pre_match", "opponent_elo_pre_match",
    "qualified_team_fifa_rank_pre_match", "qualified_team_fifa_points_pre_match",
    "opponent_fifa_rank_pre_match", "opponent_fifa_points_pre_match",
    "neutral", "is_home", "elo_diff", "fifa_points_diff", "fifa_rank_diff",
]

# Schedule team-name  →  ratings-FG team-name
NAME_MAP = {
    "Cabo Verde":      "Cape Verde",
    "Congo DR":        "DR Congo",
    "Czechia":         "Czech Republic",
    "Côte d’Ivoire":   "Ivory Coast",
    "Korea Republic":  "South Korea",
    "Türkiye":         "Turkey",
}

# Knockout match dependency order (ascending works — every feed references a lower number)
KO_MATCHES = list(range(89, 105))   # 89..104

# Bracket geometry: which round-column each knockout match sits in, and leaf order
LEFT_R32_ORDER  = [73, 75, 74, 77, 83, 84, 81, 82]
RIGHT_R32_ORDER = [76, 78, 79, 80, 86, 88, 85, 87]
FEEDERS = {
    90: (73, 75), 89: (74, 77), 93: (83, 84), 94: (81, 82),
    97: (89, 90), 98: (93, 94), 101: (97, 98),
    91: (76, 78), 92: (79, 80), 95: (86, 88), 96: (85, 87),
    99: (91, 92), 100: (95, 96), 102: (99, 100),
    104: (101, 102), 103: (101, 102),
}
COL_X = {}
for m in LEFT_R32_ORDER:  COL_X[m] = 0
for m in [90, 89, 93, 94]: COL_X[m] = 1
for m in [97, 98]:         COL_X[m] = 2
for m in [101]:            COL_X[m] = 3
COL_X[104] = 4
for m in [102]:            COL_X[m] = 5
for m in [99, 100]:        COL_X[m] = 6
for m in [91, 92, 95, 96]: COL_X[m] = 7
for m in RIGHT_R32_ORDER:  COL_X[m] = 8
COL_X[103] = 4                       # third-place play-off, drawn below the final

ROUND_LABELS_LEFT  = ["Round of 32", "Round of 16", "Quarter-finals", "Semi-finals"]
CLASS_W, CLASS_D, CLASS_L = 2, 1, 0   # label encoding used at training time


# ═══════════════════════════════════════════════════════════════════════════════
#  Data loading helpers (pure — take dataframes, return plain python structures)
# ═══════════════════════════════════════════════════════════════════════════════

def build_team_ratings(ratings_df: pd.DataFrame) -> dict:
    """Latest Elo / FIFA rank / points per team, keyed by SCHEDULE display name.

    Uses each team's most recent match (match_number_recent_to_old == 1) — the
    pre-match rating going into their last game is the best 'current' estimate.
    """
    rev = {v: k for k, v in NAME_MAP.items()}            # ratings-name → schedule-name
    latest = ratings_df[ratings_df["match_number_recent_to_old"] == 1]
    med_rank = pd.to_numeric(ratings_df["qualified_team_fifa_rank_pre_match"], errors="coerce").median()
    med_pts  = pd.to_numeric(ratings_df["qualified_team_fifa_points_pre_match"], errors="coerce").median()

    ratings = {}
    for _, r in latest.iterrows():
        rating_name = r["qualified_team"]
        display = rev.get(rating_name, rating_name)      # show schedule spelling
        elo  = float(r["qualified_team_elo_pre_match"])
        rank = pd.to_numeric(r["qualified_team_fifa_rank_pre_match"], errors="coerce")
        pts  = pd.to_numeric(r["qualified_team_fifa_points_pre_match"], errors="coerce")
        ratings[display] = {
            "elo":  elo,
            "rank": float(rank) if pd.notna(rank) else float(med_rank),
            "pts":  float(pts)  if pd.notna(pts)  else float(med_pts),
        }
    return ratings


def _parse_group_slot(s: str):
    """Parse a Round-of-32 slot string into ('W'|'R', 'A') or ('3rd', frozenset(...))."""
    s = s.strip()
    if "3rd Place" in s:
        letters = re.search(r"Group ([A-L/]+) 3rd Place", s).group(1).split("/")
        return ("3rd", frozenset(letters))
    if "Runner-up" in s:
        return (re.search(r"Group ([A-L]) Runner-up", s).group(1), 2)
    if "Winner" in s:
        return (re.search(r"Group ([A-L]) Winner", s).group(1), 1)
    raise ValueError(f"Unrecognised group slot: {s!r}")


def _parse_ko_feed(s: str):
    """Parse 'Match 74 Winner' / 'Match 101 Loser' → (74, 'W') / (101, 'L')."""
    m = re.search(r"Match (\d+) (Winner|Loser)", s.strip())
    return (int(m.group(1)), "W" if m.group(2) == "Winner" else "L")


def build_structures(schedule_df: pd.DataFrame, ratings: dict) -> dict:
    """Derive group composition, fixtures, knockout bracket slots & venue countries."""
    sched = schedule_df.sort_values("match_number")

    group_teams   = defaultdict(list)
    group_matches = defaultdict(list)
    match_country = {}

    for _, r in sched.iterrows():
        mn = int(r["match_number"])
        match_country[mn] = r["country"]
        if r["status"] == "confirmed_group_fixture":
            g = r["group"]
            for t in (r["team_a"], r["team_b"]):
                if t not in group_teams[g]:
                    group_teams[g].append(t)
            group_matches[g].append((r["team_a"], r["team_b"], r["country"]))

    # Round of 32 slot definitions (matches 73-88)
    r32, third_allowed = [], {}
    for _, r in sched[(sched["match_number"] >= 73) & (sched["match_number"] <= 88)].iterrows():
        mn = int(r["match_number"])
        sa, sb = _parse_group_slot(r["team_a"]), _parse_group_slot(r["team_b"])
        # replace ('3rd', frozenset) with ('3rd', match_no) and record allowed groups
        def norm(slot):
            if slot[0] == "3rd":
                third_allowed[mn] = slot[1]
                return ("3rd", mn)
            return slot
        r32.append((mn, norm(sa), norm(sb)))

    # Knockout feeds (matches 89-104)
    ko_feed = {}
    for _, r in sched[(sched["match_number"] >= 89)].iterrows():
        mn = int(r["match_number"])
        f1, k1 = _parse_ko_feed(r["team_a"])
        f2, k2 = _parse_ko_feed(r["team_b"])
        ko_feed[mn] = (f1, f2, k1)   # both feeds share the same kind (W or L)

    return {
        "elo":           {t: ratings[t]["elo"] for t in ratings},
        "group_teams":   dict(group_teams),
        "group_matches": dict(group_matches),
        "country":       match_country,
        "R32":           r32,
        "third_allowed": third_allowed,
        "ko_feed":       ko_feed,
        "all_teams":     sorted(ratings.keys()),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Model prediction
# ═══════════════════════════════════════════════════════════════════════════════

class Predictor:
    """Predicts (P_win, P_draw, P_loss) for team_a vs team_b, with memoisation."""

    def __init__(self, model, ratings: dict):
        self.model = model
        self.ratings = ratings
        self.cache: dict = {}
        self.cls_index = {int(c): i for i, c in enumerate(model.classes_)}

    def _features(self, a: str, b: str, country: str) -> dict:
        ra, rb = self.ratings[a], self.ratings[b]
        # Home detection: host nations (USA/Mexico/Canada) == venue country string
        if a == country:
            home, is_home_a, neutral = a, 1, 0
        elif b == country:
            home, is_home_a, neutral = b, 0, 0
        else:
            home, is_home_a, neutral = a, 1, 1          # nominal home = team_a
        if home == a:
            (h_elo, h_rank, h_pts) = (ra["elo"], ra["rank"], ra["pts"])
            (w_elo, w_rank, w_pts) = (rb["elo"], rb["rank"], rb["pts"])
        else:
            (h_elo, h_rank, h_pts) = (rb["elo"], rb["rank"], rb["pts"])
            (w_elo, w_rank, w_pts) = (ra["elo"], ra["rank"], ra["pts"])
        return {
            "home_elo_pre_match": h_elo,                "away_elo_pre_match": w_elo,
            "home_fifa_rank_pre_match": h_rank,         "home_fifa_points_pre_match": h_pts,
            "away_fifa_rank_pre_match": w_rank,         "away_fifa_points_pre_match": w_pts,
            "qualified_team_elo_pre_match": ra["elo"],  "opponent_elo_pre_match": rb["elo"],
            "qualified_team_fifa_rank_pre_match": ra["rank"],
            "qualified_team_fifa_points_pre_match": ra["pts"],
            "opponent_fifa_rank_pre_match": rb["rank"],
            "opponent_fifa_points_pre_match": rb["pts"],
            "neutral": neutral, "is_home": is_home_a,
            "elo_diff":         ra["elo"] - rb["elo"],
            "fifa_points_diff": ra["pts"] - rb["pts"],
            "fifa_rank_diff":   rb["rank"] - ra["rank"],
        }

    def wdl(self, a: str, b: str, country: str):
        key = (a, b, country)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        X = pd.DataFrame([self._features(a, b, country)], columns=MODEL_FEATURES)
        proba = self.model.predict_proba(X)[0]
        pW = float(proba[self.cls_index[CLASS_W]])
        pD = float(proba[self.cls_index[CLASS_D]])
        pL = float(proba[self.cls_index[CLASS_L]])
        s = pW + pD + pL                       # renormalise (guard float drift for rng.choice)
        res = (pW / s, pD / s, pL / s)
        self.cache[key] = res
        return res


# ═══════════════════════════════════════════════════════════════════════════════
#  Tournament simulation
# ═══════════════════════════════════════════════════════════════════════════════

def assign_thirds(third_allowed: dict, qual_groups: set) -> dict:
    """Bipartite-match the 8 qualifying 3rd-placed groups to the 8 R32 third slots,
    respecting each slot's allowed group set.  Falls back to greedy if no perfect
    matching exists."""
    slots = list(third_allowed.items())                      # [(match_no, allowed_set), ...]
    order = sorted(range(len(slots)), key=lambda i: len(slots[i][1] & qual_groups))
    assignment, used = {}, set()

    def bt(k: int) -> bool:
        if k == len(slots):
            return True
        mn, allowed = slots[order[k]]
        for g in qual_groups:
            if g in allowed and g not in used:
                used.add(g); assignment[mn] = g
                if bt(k + 1):
                    return True
                used.remove(g); del assignment[mn]
        return False

    if not bt(0):                                            # fallback: greedy
        assignment, used = {}, set()
        remaining = list(qual_groups)
        for mn, allowed in slots:
            pick = next((g for g in remaining if g in allowed and g not in used), None)
            if pick is None:
                pick = next((g for g in remaining if g not in used), None)
            if pick is not None:
                used.add(pick); assignment[mn] = pick
    return assignment


def _play(pred: Predictor, a: str, b: str, country: str, rng, mode: str):
    """Knockout result — draws resolved 50/50 (penalties).  Returns (winner, loser)."""
    pW, pD, pL = pred.wdl(a, b, country)
    p_a = pW + 0.5 * pD
    if mode == "chalk":
        w = a if p_a >= 0.5 else b
    else:
        w = a if rng.random() < p_a else b
    return (w, b) if w == a else (w, a)


def simulate_tournament(pred: Predictor, S: dict, group_probs: dict, rng, mode: str) -> dict:
    # ── Group stage ──
    standings, points = {}, {}
    for g, matches in S["group_matches"].items():
        pts = {t: 0 for t in S["group_teams"][g]}
        for (a, b, country) in matches:
            p = group_probs[(a, b, country)]
            o = int(np.argmax(p)) if mode == "chalk" else int(rng.choice(3, p=p))
            if o == 0:                      # team_a win
                pts[a] += 3
            elif o == 1:                    # draw
                pts[a] += 1; pts[b] += 1
            else:                           # team_b win
                pts[b] += 3
        ranked = sorted(S["group_teams"][g], key=lambda t: (pts[t], S["elo"][t]), reverse=True)
        standings[g], points[g] = ranked, pts

    # ── Best 8 third-placed teams ──
    thirds = [(points[g][standings[g][2]], S["elo"][standings[g][2]], g) for g in standings]
    thirds.sort(key=lambda x: (x[0], x[1]), reverse=True)
    qual_groups = {g for _, _, g in thirds[:8]}
    third_assign = assign_thirds(S["third_allowed"], qual_groups)

    def team_of(slot):
        if slot[0] == "3rd":
            g = third_assign.get(slot[1])
            return standings[g][2] if g else None
        g, pos = slot
        return standings[g][pos - 1]

    # ── Knockout rounds ──
    winners, losers, teams_at = {}, {}, {}
    for (mn, sA, sB) in S["R32"]:
        a, b = team_of(sA), team_of(sB)
        teams_at[mn] = (a, b)
        winners[mn], losers[mn] = _play(pred, a, b, S["country"][mn], rng, mode)
    for mn in KO_MATCHES:
        f1, f2, kind = S["ko_feed"][mn]
        src = losers if kind == "L" else winners
        a, b = src[f1], src[f2]
        teams_at[mn] = (a, b)
        winners[mn], losers[mn] = _play(pred, a, b, S["country"][mn], rng, mode)

    return {"standings": standings, "points": points, "qual_groups": qual_groups,
            "winners": winners, "losers": losers, "teams_at": teams_at}


def run_monte_carlo(pred: Predictor, S: dict, group_probs: dict, n_sims: int, seed: int):
    rng = np.random.default_rng(seed)
    first  = Counter(); second = Counter(); third_q = Counter()
    xpts   = defaultdict(float)
    reach  = {k: Counter() for k in ("R16", "QF", "SF", "Final", "Champion")}

    for _ in range(n_sims):
        res = simulate_tournament(pred, S, group_probs, rng, "random")
        for g, ranked in res["standings"].items():
            first[ranked[0]]  += 1
            second[ranked[1]] += 1
            if g in res["qual_groups"]:
                third_q[ranked[2]] += 1
            for t in ranked:
                xpts[t] += res["points"][g][t]
        w = res["winners"]
        for mn in range(73, 89):  reach["R16"][w[mn]]   += 1
        for mn in range(89, 97):  reach["QF"][w[mn]]    += 1
        for mn in range(97, 101): reach["SF"][w[mn]]    += 1
        for mn in (101, 102):     reach["Final"][w[mn]] += 1
        reach["Champion"][w[104]] += 1

    # Group tables
    group_rows = {}
    for g, teams in S["group_teams"].items():
        rows = []
        for t in teams:
            p1 = first[t] / n_sims
            p2 = second[t] / n_sims
            p3 = third_q[t] / n_sims
            rows.append({
                "Team": t,
                "xPts": round(xpts[t] / n_sims, 2),
                "Win Grp %":  round(100 * p1, 1),
                "Runner-up %": round(100 * p2, 1),
                "Best-3rd %": round(100 * p3, 1),
                "Advance %":  round(100 * (p1 + p2 + p3), 1),
            })
        group_rows[g] = pd.DataFrame(rows).sort_values(
            ["Advance %", "xPts"], ascending=False).reset_index(drop=True)

    # Championship odds
    odds = pd.DataFrame([{
        "Team": t,
        "Reach SF %":    round(100 * reach["SF"][t] / n_sims, 1),
        "Reach Final %": round(100 * reach["Final"][t] / n_sims, 1),
        "Win Cup %":     round(100 * reach["Champion"][t] / n_sims, 1),
    } for t in S["all_teams"]]).sort_values("Win Cup %", ascending=False).reset_index(drop=True)

    return group_rows, odds


# ═══════════════════════════════════════════════════════════════════════════════
#  Bracket diagram (matplotlib, left/right draw)
# ═══════════════════════════════════════════════════════════════════════════════

def _short(name: str, n: int = 14) -> str:
    return name if name is None or len(name) <= n else name[: n - 1] + "…"


def draw_bracket(res: dict, title: str):
    teams_at, winners = res["teams_at"], res["winners"]

    # y-coordinates: R32 leaves evenly spaced; each parent = mean of its two feeders
    y = {}
    for i, m in enumerate(LEFT_R32_ORDER):  y[m] = 7 - i
    for i, m in enumerate(RIGHT_R32_ORDER): y[m] = 7 - i
    for parent in [90, 89, 93, 94, 91, 92, 95, 96, 97, 98, 99, 100, 101, 102, 104]:
        c1, c2 = FEEDERS[parent]
        y[parent] = (y[c1] + y[c2]) / 2
    y[103] = -1.6                                   # third-place playoff below the final

    COLW, ROWH, BOXW, BOXH = 3.0, 1.0, 2.5, 0.62

    fig, ax = plt.subplots(figsize=(20, 11))
    ax.set_xlim(-1.4, 9 * COLW * 0.34 + 1.4)
    ax.axis("off")

    def px(m):  # x-centre of a match box
        return COL_X[m] * (COLW * 0.34)

    def py(m):
        return y[m] * ROWH

    def draw_box(m):
        if m not in teams_at:
            return
        a, b = teams_at[m]
        w = winners.get(m)
        x0, y0 = px(m) - BOXW / 2, py(m) - BOXH / 2
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0, y0), BOXW, BOXH, boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=0.8, edgecolor="#888", facecolor="white", zorder=3))
        ax.plot([x0, x0 + BOXW], [py(m), py(m)], color="#ddd", lw=0.5, zorder=3)
        for line_team, yy in ((a, py(m) + BOXH / 4), (b, py(m) - BOXH / 4)):
            won = (line_team == w)
            ax.text(x0 + 0.06, yy, _short(line_team) if line_team else "—",
                    va="center", ha="left", fontsize=7.5,
                    fontweight="bold" if won else "normal",
                    color="#0a7d28" if won else "#333", zorder=4)

    def connect(parent):
        """Draw bracket connector lines from a parent's two feeders."""
        c1, c2 = FEEDERS[parent]
        if c1 not in COL_X or parent not in COL_X:
            return
        left_side = COL_X[c1] < COL_X[parent]
        cx = px(c1) + (BOXW / 2 if left_side else -BOXW / 2)
        mid = (cx + (px(parent) - BOXW / 2 if left_side else px(parent) + BOXW / 2)) / 2
        for c in (c1, c2):
            ax.plot([px(c) + (BOXW / 2 if left_side else -BOXW / 2), mid],
                    [py(c), py(c)], color="#bbb", lw=0.9, zorder=1)
        ax.plot([mid, mid], [py(c1), py(c2)], color="#bbb", lw=0.9, zorder=1)
        ax.plot([mid, px(parent) + (-BOXW / 2 if left_side else BOXW / 2)],
                [py(parent), py(parent)], color="#bbb", lw=0.9, zorder=1)

    for parent in [90, 89, 93, 94, 97, 98, 101, 91, 92, 95, 96, 99, 100, 102, 104]:
        connect(parent)
    for m in list(range(73, 103)) + [104, 103]:
        draw_box(m)

    # Round headers
    top_y = 7 * ROWH + 0.7
    for lbl, xcol in zip(ROUND_LABELS_LEFT, [0, 1, 2, 3]):
        ax.text(xcol * (COLW * 0.34), top_y, lbl, ha="center", fontsize=9,
                fontweight="bold", color="#555")
    ax.text(4 * (COLW * 0.34), top_y, "FINAL", ha="center", fontsize=11,
            fontweight="bold", color="#b8860b")
    for lbl, xcol in zip(reversed(ROUND_LABELS_LEFT), [5, 6, 7, 8]):
        ax.text(xcol * (COLW * 0.34), top_y, lbl, ha="center", fontsize=9,
                fontweight="bold", color="#555")

    # Champion banner + third-place label
    champ = winners.get(104)
    ax.text(4 * (COLW * 0.34), py(104) + BOXH / 2 + 0.25,
            f"CHAMPION: {champ}", ha="center", fontsize=12, fontweight="bold", color="#0a7d28")
    ax.text(4 * (COLW * 0.34), py(103) + BOXH / 2 + 0.18, "Third-place play-off",
            ha="center", fontsize=8, color="#777")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=18)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  Streamlit cached resource / data loaders
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Connecting to Hopsworks & loading model…")
def load_resources():
    project = hopsworks.login()
    fs = project.get_feature_store()
    mr = project.get_model_registry()

    model_meta = mr.get_best_model(MODEL_NAME, metric="test_accuracy", direction="max")
    model_dir = model_meta.download()
    model = joblib.load(os.path.join(model_dir, "xgb_model.pkl"))

    schedule_df = fs.get_feature_group(SCHEDULE_FG, version=1).read(dataframe_type="pandas")
    ratings_df  = fs.get_feature_group(RATINGS_FG, version=1).read(dataframe_type="pandas")

    ratings = build_team_ratings(ratings_df)
    S = build_structures(schedule_df, ratings)
    pred = Predictor(model, ratings)

    # Pre-compute all 72 group-match probabilities once
    group_probs = {}
    for matches in S["group_matches"].values():
        for (a, b, country) in matches:
            group_probs[(a, b, country)] = pred.wdl(a, b, country)

    return {"model_meta": model_meta, "pred": pred, "S": S,
            "group_probs": group_probs, "n_teams": len(ratings)}


@st.cache_data(show_spinner="Running Monte-Carlo rollouts…")
def cached_monte_carlo(_pred, _S, _group_probs, n_sims: int, seed: int):
    return run_monte_carlo(_pred, _S, _group_probs, n_sims, seed)


# ═══════════════════════════════════════════════════════════════════════════════
#  UI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(page_title="WC2026 Monte-Carlo Simulator", layout="wide")
    st.title("⚽ World Cup 2026 — Monte-Carlo Tournament Simulator")
    st.caption(
        "XGBoost match-result model (`wc2026_match_result_xgb`) applied to the "
        "`wc2026_schedule`, rolled out thousands of times to estimate how the "
        "tournament unfolds."
    )

    R = load_resources()
    pred, S, group_probs = R["pred"], R["S"], R["group_probs"]

    with st.sidebar:
        st.header("Simulation controls")
        n_sims = st.select_slider("Monte-Carlo rollouts", options=[500, 1000, 2000, 3000, 5000], value=2000)
        seed = st.number_input("Random seed", min_value=0, max_value=10_000, value=42, step=1)
        bracket_mode = st.radio("Bracket diagram shows", ["Most-likely (chalk)", "🎲 One random simulation"])
        if st.button("🔁 Re-run"):
            st.cache_data.clear()
        mm = R["model_meta"]
        st.divider()
        st.markdown(f"**Model:** `{mm.name}` v{mm.version}")
        st.markdown(f"**Teams:** {R['n_teams']}  ·  **Group fixtures:** "
                    f"{sum(len(v) for v in S['group_matches'].values())}")
        st.json(mm.training_metrics)

    # ── Monte-Carlo aggregates ──
    group_rows, odds = cached_monte_carlo(pred, S, group_probs, int(n_sims), int(seed))

    # ── Group tables ──
    st.header("Group stage — qualification probabilities")
    st.caption(f"Across {n_sims:,} simulated tournaments. "
               "**Advance %** = finish 1st, 2nd, or qualify as one of the 8 best 3rd-placed teams.")
    groups = sorted(S["group_teams"].keys())
    for row_start in range(0, len(groups), 3):
        cols = st.columns(3)
        for col, g in zip(cols, groups[row_start:row_start + 3]):
            with col:
                st.subheader(f"Group {g}")
                df = group_rows[g]
                st.dataframe(
                    df.style
                      .background_gradient(subset=["Advance %"], cmap="Greens", vmin=0, vmax=100)
                      .format({"xPts": "{:.2f}"}),
                    hide_index=True, use_container_width=True,
                )

    # ── Knockout bracket ──
    st.header("Knockout bracket")
    if bracket_mode.startswith("Most"):
        st.caption("Most-likely bracket: group seeds and every knockout tie resolved to the "
                   "higher-probability side (penalties counted as 50/50).")
        res = simulate_tournament(pred, S, group_probs, np.random.default_rng(int(seed)), "chalk")
        bracket_title = "Most-likely bracket (model favourites advance)"
    else:
        st.caption("A single random Monte-Carlo rollout — upsets included. Change the seed or "
                   "re-run for a different draw.")
        res = simulate_tournament(pred, S, group_probs, np.random.default_rng(int(seed) + 1), "random")
        bracket_title = f"Random simulated tournament (seed {int(seed)})"

    st.pyplot(draw_bracket(res, bracket_title), use_container_width=True)

    # ── Championship odds ──
    st.header("Championship odds")
    st.dataframe(
        odds.head(15).style
            .background_gradient(subset=["Win Cup %"], cmap="YlOrBr", vmin=0, vmax=float(odds["Win Cup %"].max()))
            .format({"Reach SF %": "{:.1f}", "Reach Final %": "{:.1f}", "Win Cup %": "{:.1f}"}),
        hide_index=True, use_container_width=True,
    )


if __name__ == "__main__":
    main()
