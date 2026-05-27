"""
World Cup 2026 — Batch Inference Pipeline  (Hopsworks)
═════════════════════════════════════════════════════════════════════════════
This is the BATCH-INFERENCE twin of the Streamlit Monte-Carlo simulator (app.py).
Instead of rendering predictions in a web UI, it materialises them into three
offline feature groups so they can be served to dashboards (Superset) or other
downstream consumers.

It reuses the *exact* prediction logic from app.py:
  1. Download  wc2026_match_result_xgb  from the model registry.
  2. Read  wc2026_schedule  (fixtures + bracket slots) and
     wc2026_qualified_teams_match_ratings  (latest Elo / FIFA ratings).
  3. For every fixture build the model's pre-match feature vector and predict
     P(win) / P(draw) / P(loss) from team_a's perspective.
  4. Run an N-iteration Monte-Carlo rollout of the whole tournament for the
     group-qualification and championship odds, and a single "chalk"
     (most-likely) rollout to resolve concrete knockout match-ups.

Outputs (offline feature groups, online_enabled=False, stream=False):
  • wc2026_match_predictions   — one row per fixture (all 104): W/D/L probs +
                                 predicted winner.  Group match-ups are real;
                                 knockout match-ups come from the chalk bracket.
  • wc2026_group_standings     — one row per (group, team): expected group points
                                 (xPts) + qualification probabilities + the
                                 chalk-bracket final standing.
  • wc2026_championship_odds   — one row per team: probability of reaching each
                                 knockout round and of winning the cup.

The pure logic functions are copied from app.py (which depends on streamlit);
this script has no streamlit dependency so it runs headless as a Hopsworks job.
"""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

import hopsworks

# ── Model / feature-store identifiers ──────────────────────────────────────────
MODEL_NAME  = "wc2026_match_result_xgb"
SCHEDULE_FG = "wc2026_schedule"
RATINGS_FG  = "wc2026_qualified_teams_match_ratings"

# Output feature groups (with versions).
# standings/odds are snapshot aggregates: a stable event_time (AS_OF) means
# re-runs UPSERT on the primary key instead of appending a fresh time-partition.
PRED_FG       = "wc2026_match_predictions";  PRED_VERSION      = 1
STANDINGS_FG  = "wc2026_group_standings";    STANDINGS_VERSION = 2
ODDS_FG       = "wc2026_championship_odds";   ODDS_VERSION      = 2

AS_OF  = pd.Timestamp("2026-06-11")   # WC2026 kickoff — stable event_time for snapshots

N_SIMS = 2000      # Monte-Carlo rollouts (matches the app default)
SEED   = 42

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

KO_MATCHES = list(range(89, 105))   # 89..104

LEFT_R32_ORDER  = [73, 75, 74, 77, 83, 84, 81, 82]
RIGHT_R32_ORDER = [76, 78, 79, 80, 86, 88, 85, 87]
FEEDERS = {
    90: (73, 75), 89: (74, 77), 93: (83, 84), 94: (81, 82),
    97: (89, 90), 98: (93, 94), 101: (97, 98),
    91: (76, 78), 92: (79, 80), 95: (86, 88), 96: (85, 87),
    99: (91, 92), 100: (95, 96), 102: (99, 100),
    104: (101, 102), 103: (101, 102),
}
CLASS_W, CLASS_D, CLASS_L = 2, 1, 0   # label encoding used at training time


# ═══════════════════════════════════════════════════════════════════════════════
#  Data loading helpers  (copied verbatim from app.py)
# ═══════════════════════════════════════════════════════════════════════════════

def build_team_ratings(ratings_df: pd.DataFrame) -> dict:
    """Latest Elo / FIFA rank / points per team, keyed by SCHEDULE display name."""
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
#  Model prediction  (copied verbatim from app.py)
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
#  Tournament simulation  (copied verbatim from app.py)
# ═══════════════════════════════════════════════════════════════════════════════

def assign_thirds(third_allowed: dict, qual_groups: set) -> dict:
    """Bipartite-match the 8 qualifying 3rd-placed groups to the 8 R32 third slots."""
    slots = list(third_allowed.items())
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
            if o == 0:
                pts[a] += 3
            elif o == 1:
                pts[a] += 1; pts[b] += 1
            else:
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
    """Aggregate group qualification probabilities, xPts and per-round reach counts."""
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

    # Per-group qualification table
    group_rows = {}
    for g, teams in S["group_teams"].items():
        rows = []
        for t in teams:
            p1 = first[t] / n_sims
            p2 = second[t] / n_sims
            p3 = third_q[t] / n_sims
            rows.append({
                "team": t,
                "expected_points": round(xpts[t] / n_sims, 2),
                "win_group_pct":   round(100 * p1, 1),
                "runner_up_pct":   round(100 * p2, 1),
                "best_third_pct":  round(100 * p3, 1),
                "advance_pct":     round(100 * (p1 + p2 + p3), 1),
            })
        group_rows[g] = rows

    # Per-team progression odds
    progression = {}
    for t in S["all_teams"]:
        progression[t] = {
            "reach_r16_pct":   round(100 * reach["R16"][t]      / n_sims, 1),
            "reach_qf_pct":    round(100 * reach["QF"][t]       / n_sims, 1),
            "reach_sf_pct":    round(100 * reach["SF"][t]       / n_sims, 1),
            "reach_final_pct": round(100 * reach["Final"][t]    / n_sims, 1),
            "win_cup_pct":     round(100 * reach["Champion"][t] / n_sims, 1),
        }

    return group_rows, progression


# ═══════════════════════════════════════════════════════════════════════════════
#  Prediction → DataFrame builders
# ═══════════════════════════════════════════════════════════════════════════════

OUTCOME_LABEL = {0: "team_a_win", 1: "draw", 2: "team_b_win"}


def build_match_predictions(schedule_df: pd.DataFrame, pred: Predictor,
                            group_probs: dict, chalk: dict) -> pd.DataFrame:
    """One row per fixture (all 104).  Group match-ups are the real fixtures;
    knockout match-ups are taken from the chalk (most-likely) bracket."""
    meta = {int(r["match_number"]): r for _, r in schedule_df.iterrows()}
    teams_at, winners = chalk["teams_at"], chalk["winners"]
    rows = []

    for mn in sorted(meta):
        r = meta[mn]
        stage   = r["stage"]
        country = r["country"]
        is_ko   = r["status"] != "confirmed_group_fixture"

        if not is_ko:
            a, b = r["team_a"], r["team_b"]
            pW, pD, pL = group_probs[(a, b, country)]
            o = int(np.argmax([pW, pD, pL]))
            outcome = OUTCOME_LABEL[o]
            winner  = a if o == 0 else ("Draw" if o == 1 else b)
            conf    = max(pW, pD, pL)
            grp     = r["group"]
        else:
            a, b = teams_at.get(mn, (None, None))
            if a is None or b is None:
                continue
            pW, pD, pL = pred.wdl(a, b, country)
            p_a = pW + 0.5 * pD                       # win incl. penalties
            winner  = winners[mn]
            outcome = "team_a_win" if winner == a else "team_b_win"
            conf    = p_a if winner == a else (1 - p_a)
            grp     = ""

        rows.append({
            "match_number":     mn,
            "stage":            stage,
            "group_name":       grp if isinstance(grp, str) else "",
            "match_date":       r["date"],
            "team_a":           a,
            "team_b":           b,
            "venue":            r["venue"],
            "city":             r["city"],
            "country":          country,
            "prob_team_a_win":  round(100 * pW, 1),
            "prob_draw":        round(100 * pD, 1),
            "prob_team_b_win":  round(100 * pL, 1),
            "predicted_outcome": outcome,
            "predicted_winner": winner,
            "confidence":       round(100 * conf, 1),
            "is_knockout":      bool(is_ko),
        })

    df = pd.DataFrame(rows)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    return df


def build_group_standings(group_rows: dict, chalk: dict, now: pd.Timestamp) -> pd.DataFrame:
    """One row per (group, team): MC qualification odds + chalk final standing."""
    standings, points, qual_groups = chalk["standings"], chalk["points"], chalk["qual_groups"]
    rows = []
    for g in sorted(group_rows):
        ranked = standings[g]                          # chalk order, best first
        rank_of = {t: i + 1 for i, t in enumerate(ranked)}
        for row in group_rows[g]:
            t = row["team"]
            rk = rank_of[t]
            qualified = rk <= 2 or (rk == 3 and g in qual_groups)
            rows.append({
                "group_name":      g,
                "team":            t,
                "expected_points": row["expected_points"],
                "win_group_pct":   row["win_group_pct"],
                "runner_up_pct":   row["runner_up_pct"],
                "best_third_pct":  row["best_third_pct"],
                "advance_pct":     row["advance_pct"],
                "chalk_rank":      int(rk),
                "chalk_points":    int(points[g][t]),
                "chalk_qualified": bool(qualified),
                "as_of_date":      now,
            })
    df = pd.DataFrame(rows).sort_values(["group_name", "advance_pct"],
                                        ascending=[True, False]).reset_index(drop=True)
    return df


def build_championship_odds(progression: dict, chalk: dict, now: pd.Timestamp) -> pd.DataFrame:
    """One row per team: per-round reach odds + chalk champion flag."""
    champ = chalk["winners"].get(104)
    rows = []
    for t, p in progression.items():
        rows.append({
            "team":                  t,
            "reach_r16_pct":         p["reach_r16_pct"],
            "reach_qf_pct":          p["reach_qf_pct"],
            "reach_sf_pct":          p["reach_sf_pct"],
            "reach_final_pct":       p["reach_final_pct"],
            "win_cup_pct":           p["win_cup_pct"],
            "is_predicted_champion": bool(t == champ),
            "as_of_date":            now,
        })
    df = pd.DataFrame(rows).sort_values("win_cup_pct", ascending=False).reset_index(drop=True)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature-group writer
# ═══════════════════════════════════════════════════════════════════════════════

def write_fg(fs, df, *, name, version, primary_key, description, event_time=None):
    print(f"\n=> feature group '{name}' (v{version})  —  {len(df)} rows x {df.shape[1]} cols")
    fg = fs.get_or_create_feature_group(
        name=name,
        version=version,
        description=description,
        primary_key=primary_key,
        event_time=event_time,
        online_enabled=False,
        stream=False,
    )
    fg.insert(df, wait=True)
    print(f"   inserted {len(df)} rows into '{name}'")
    return fg


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("── WC2026 batch inference ──────────────────────────────────────────────")
    project = hopsworks.login()
    fs = project.get_feature_store()
    mr = project.get_model_registry()

    # 1) Model
    model_meta = mr.get_best_model(MODEL_NAME, metric="test_accuracy", direction="max")
    model_dir  = model_meta.download()
    model = joblib.load(os.path.join(model_dir, "xgb_model.pkl"))
    print(f"Model: {model_meta.name} v{model_meta.version}  "
          f"(test_accuracy={model_meta.training_metrics.get('test_accuracy')})")

    # 2) Source feature groups
    schedule_df = fs.get_feature_group(SCHEDULE_FG, version=1).read(dataframe_type="pandas")
    ratings_df  = fs.get_feature_group(RATINGS_FG,  version=1).read(dataframe_type="pandas")
    print(f"Schedule: {len(schedule_df)} fixtures   Ratings: {len(ratings_df)} rows")

    # 3) Structures + predictor
    ratings = build_team_ratings(ratings_df)
    S = build_structures(schedule_df, ratings)
    pred = Predictor(model, ratings)

    # Pre-compute every group match-up probability (team_a perspective)
    group_probs = {}
    for matches in S["group_matches"].values():
        for (a, b, country) in matches:
            group_probs[(a, b, country)] = pred.wdl(a, b, country)
    print(f"Teams: {len(ratings)}   Group fixtures: {len(group_probs)}")

    # 4) Chalk (most-likely) bracket resolves concrete knockout match-ups
    chalk = simulate_tournament(pred, S, group_probs, np.random.default_rng(SEED), "chalk")
    print(f"Chalk champion: {chalk['winners'].get(104)}")

    # 5) Monte-Carlo aggregates
    print(f"Running {N_SIMS} Monte-Carlo rollouts ...")
    group_rows, progression = run_monte_carlo(pred, S, group_probs, N_SIMS, SEED)

    # 6) Build output dataframes.  Snapshots use a stable AS_OF event_time so
    #    re-runs upsert on the primary key rather than appending a new partition.
    preds_df     = build_match_predictions(schedule_df, pred, group_probs, chalk)
    standings_df = build_group_standings(group_rows, chalk, AS_OF)
    odds_df      = build_championship_odds(progression, chalk, AS_OF)

    print(f"\nmatch_predictions : {len(preds_df)} rows")
    print(f"group_standings   : {len(standings_df)} rows")
    print(f"championship_odds : {len(odds_df)} rows")
    print("\nTop championship odds:")
    print(odds_df[["team", "reach_sf_pct", "reach_final_pct", "win_cup_pct"]].head(8).to_string(index=False))

    # 7) Write feature groups
    write_fg(
        fs, preds_df,
        name=PRED_FG, version=PRED_VERSION,
        primary_key=["match_number"], event_time="match_date",
        description=(
            "WC2026 per-fixture predictions from wc2026_match_result_xgb: one row per "
            "match (group + knockout) with P(team_a win)/P(draw)/P(team_b win) %, "
            "predicted winner and confidence. Knockout match-ups come from the "
            "most-likely (chalk) bracket."
        ),
    )
    write_fg(
        fs, standings_df,
        name=STANDINGS_FG, version=STANDINGS_VERSION,
        primary_key=["group_name", "team"], event_time="as_of_date",
        description=(
            "WC2026 expected group standings. Per (group, team): expected group points "
            f"(xPts) and qualification probabilities over {N_SIMS} Monte-Carlo rollouts, "
            "plus the chalk-bracket final standing (rank/points/qualified)."
        ),
    )
    write_fg(
        fs, odds_df,
        name=ODDS_FG, version=ODDS_VERSION,
        primary_key=["team"], event_time="as_of_date",
        description=(
            "WC2026 championship odds per team: probability of reaching R16 / QF / SF / "
            f"Final and of winning the cup over {N_SIMS} Monte-Carlo rollouts, plus the "
            "chalk-bracket champion flag."
        ),
    )

    print("\n✓ Batch inference complete — 3 feature groups written.")


if __name__ == "__main__":
    main()
