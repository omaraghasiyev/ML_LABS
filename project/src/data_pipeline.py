
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import requests
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

PROJECT = ROOT / "project"
DATA = PROJECT / "data"
RAW = DATA / "raw"
RESULTS = PROJECT / "results"

RAW.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

SEASONS = ["2122", "2223", "2324", "2425"]

BASE_URL = "https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/premier-league"

COLUMNS = [
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR"
]


def download_data():

    frames = []

    for season in SEASONS:

        path = RAW / f"E0_{season}.csv"

        if not path.exists():

            url = f"{BASE_URL}/season-{season}.csv"

            print(f"Downloading season {season}...")

            response = requests.get(
                url,
                timeout=60
            )

            response.raise_for_status()

            path.write_bytes(response.content)

        df = pd.read_csv(path)

        df = df[COLUMNS].copy()

        df["Season"] = season

        df["Date"] = pd.to_datetime(
            df["Date"],
            format="%Y-%m-%d",
            errors="raise"
        )

        frames.append(df)

        print(f"Season {season}: {len(df)} matches")

    return pd.concat(
        frames,
        ignore_index=True
    )


def validate_data(df):

    if df.isna().any().any():

        raise ValueError("Missing values detected!")

    if not df["FTR"].isin(["H", "D", "A"]).all():

        raise ValueError("Invalid match outcomes!")

    if (df[["FTHG", "FTAG"]] < 0).any().any():

        raise ValueError("Invalid goal values!")

    duplicates = df.duplicated(
        subset=[
            "Season",
            "Date",
            "HomeTeam",
            "AwayTeam"
        ]
    ).sum()

    if duplicates:

        raise ValueError("Duplicate matches detected!")

    if (df["HomeTeam"] == df["AwayTeam"]).any():

        raise ValueError("Invalid team pairing!")

    expected = np.select(
        [
            df["FTHG"] > df["FTAG"],
            df["FTHG"] < df["FTAG"]
        ],
        ["H", "A"],
        default="D"
    )

    if not (df["FTR"] == expected).all():

        raise ValueError("Inconsistent match labels!")

    print("\nData validation: PASSED")
    print("Missing values: 0")
    print("Duplicate matches: 0")
    print("Invalid labels: 0")


def team_features(history, prefix, venue):

    recent = history[-5:]

    venue_history = [
        match for match in history
        if match["venue"] == venue
    ]

    return {
        f"{prefix}_points_last5":
            sum(x["points"] for x in recent),

        f"{prefix}_goals_scored_last5":
            np.mean([x["gf"] for x in recent]),

        f"{prefix}_goals_conceded_last5":
            np.mean([x["ga"] for x in recent]),

        f"{prefix}_season_ppg":
            np.mean([x["points"] for x in history]),

        f"{prefix}_venue_ppg":
            np.mean([
                x["points"]
                for x in venue_history
            ]) if venue_history else np.mean([
                x["points"] for x in history
            ])
    }


def create_features(df):

    rows = []

    df = df.sort_values("Date")

    for season, season_df in df.groupby(
        "Season",
        sort=False
    ):

        history = defaultdict(list)

        for date, daily_matches in season_df.groupby(
            "Date",
            sort=True
        ):

            # Generate features using past dates only.

            for _, match in daily_matches.iterrows():

                home = match["HomeTeam"]
                away = match["AwayTeam"]

                if (
                    len(history[home]) < 5
                    or len(history[away]) < 5
                ):
                    continue

                row = {
                    "Date": date,
                    "Season": season,
                    "HomeTeam": home,
                    "AwayTeam": away
                }

                row.update(
                    team_features(
                        history[home],
                        "home",
                        "home"
                    )
                )

                row.update(
                    team_features(
                        history[away],
                        "away",
                        "away"
                    )
                )

                row["form_difference"] = (
                    row["home_points_last5"]
                    - row["away_points_last5"]
                )

                row["goal_difference"] = (
                    row["home_goals_scored_last5"]
                    - row["away_goals_scored_last5"]
                )

                row["target"] = match["FTR"]

                rows.append(row)

            # Update history only after all matches
            # from the current date are processed.

            for _, match in daily_matches.iterrows():

                home = match["HomeTeam"]
                away = match["AwayTeam"]

                hg = int(match["FTHG"])
                ag = int(match["FTAG"])

                if hg > ag:
                    hp, ap = 3, 0
                elif hg < ag:
                    hp, ap = 0, 3
                else:
                    hp, ap = 1, 1

                history[home].append({
                    "points": hp,
                    "gf": hg,
                    "ga": ag,
                    "venue": "home"
                })

                history[away].append({
                    "points": ap,
                    "gf": ag,
                    "ga": hg,
                    "venue": "away"
                })

    return pd.DataFrame(rows)


def main():

    print("=== EPL PROJECT: DATA PIPELINE ===")

    raw_data = download_data()

    print("\nTotal raw matches:", len(raw_data))

    validate_data(raw_data)

    processed = create_features(raw_data)

    processed = processed.sort_values(
        "Date"
    ).reset_index(drop=True)

    split_map = {
        "2122": "train",
        "2223": "train",
        "2324": "validation",
        "2425": "test"
    }

    processed["split"] = processed[
        "Season"
    ].map(split_map)

    output = DATA / "processed_matches.csv"

    processed.to_csv(
        output,
        index=False
    )

    dataset_hash = hashlib.sha256(
        output.read_bytes()
    ).hexdigest()

    metadata = {
        "source": "Football-Data.co.uk",
        "seasons": SEASONS,
        "raw_matches": len(raw_data),
        "processed_matches": len(processed),
        "excluded_warmup_matches":
            len(raw_data) - len(processed),
        "split_counts": processed[
            "split"
        ].value_counts().to_dict(),
        "target_distribution": processed[
            "target"
        ].value_counts().to_dict(),
        "sha256": dataset_hash
    }

    with open(
        RESULTS / "data_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(metadata, f, indent=4)

    print("\n=== DATA SUMMARY ===")

    print("Processed matches:", len(processed))

    print("\nDataset split:")

    print(processed["split"].value_counts())

    print("\nTarget distribution:")

    print(processed["target"].value_counts())

    print("\nMissing values:", processed.isna().sum().sum())

    print("Dataset SHA256:", dataset_hash)

    print("\nProcessed dataset saved:", output)

    print("Data pipeline complete!")


if __name__ == "__main__":
    main()
