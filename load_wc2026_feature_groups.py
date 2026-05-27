"""Read the 3 World Cup 2026 CSV files and write each to its own offline feature group.

Datasets:
  1. wc2026_qualified_teams_last_15_competitive_match_ratings_updated_fifa.csv
       -> wc2026_qualified_teams_match_ratings   (match results + Elo/FIFA pre-match ratings)
  2. wc2026_qualified_teams_last_15_competitive_matches.csv
       -> wc2026_qualified_teams_matches          (match results only)
  3. world-cup-2026-schedule.csv
       -> wc2026_schedule                          (the 2026 tournament fixture list)

All three are offline-only feature groups (online_enabled=False, stream=False):
historical/reference data used for analytics and model training, no real-time serving.
"""

import os
import pandas as pd
import hopsworks

# CSV files live next to this script in the persistent FUSE home dir.
BASE_DIR = "/hopsfs/Users/meb10000"


def load_csv(filename: str, date_col: str = "date") -> pd.DataFrame:
    """Read a CSV into a DataFrame and parse the event-time column to datetime."""
    path = os.path.join(BASE_DIR, filename)
    df = pd.read_csv(path)
    # Parse the match/fixture date so it can be used as the feature group event_time.
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    print(f"  read {filename}: {df.shape[0]} rows x {df.shape[1]} cols")
    return df


def write_fg(fs, df, *, name, primary_key, event_time, description):
    """Create (or get) an offline feature group and insert the DataFrame."""
    print(f"\n=> feature group '{name}' (v1)")
    fg = fs.get_or_create_feature_group(
        name=name,
        version=1,
        description=description,
        primary_key=primary_key,
        event_time=event_time,
        online_enabled=False,   # offline-only: writes directly to Delta Lake
        stream=False,
    )
    # Small datasets -> wait for the offline write to complete for reliable ordering.
    fg.insert(df, wait=True)
    print(f"   inserted {len(df)} rows into '{name}'")
    return fg


def main():
    project = hopsworks.login()
    fs = project.get_feature_store()

    # 1) Match results + Elo/FIFA pre-match ratings
    ratings_df = load_csv(
        "wc2026_qualified_teams_last_15_competitive_match_ratings_updated_fifa.csv"
    )
    write_fg(
        fs, ratings_df,
        name="wc2026_qualified_teams_match_ratings",
        primary_key=["qualified_team", "match_id"],
        event_time="date",
        description=(
            "Last 15 competitive matches per WC2026 qualified team, enriched with "
            "pre-match Elo and FIFA ranking/points for both sides."
        ),
    )

    # 2) Match results only (no ratings)
    matches_df = load_csv(
        "wc2026_qualified_teams_last_15_competitive_matches.csv"
    )
    write_fg(
        fs, matches_df,
        name="wc2026_qualified_teams_matches",
        primary_key=["qualified_team", "match_id"],
        event_time="date",
        description=(
            "Last 15 competitive matches per WC2026 qualified team "
            "(results, opponent, tournament, venue)."
        ),
    )

    # 3) World Cup 2026 fixture schedule
    schedule_df = load_csv("world-cup-2026-schedule.csv")
    write_fg(
        fs, schedule_df,
        name="wc2026_schedule",
        primary_key=["match_number"],
        event_time="date",
        description="World Cup 2026 match schedule (stage, group, teams, venue, kickoff times).",
    )

    print("\nAll 3 feature groups written.")


if __name__ == "__main__":
    main()
