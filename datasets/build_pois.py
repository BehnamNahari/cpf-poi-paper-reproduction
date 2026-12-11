from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "stay_points"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "poi"
)


def load_stay_points() -> pd.DataFrame:
    files = sorted(INPUT_ROOT.glob("user_*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No stay-point files found:\n{INPUT_ROOT}"
        )

    frames = []

    for file in files:
        try:
            df = pd.read_csv(
                file,
                parse_dates=[
                    "start_time",
                    "end_time",
                ],
            )
        except pd.errors.EmptyDataError:
            continue

        if not df.empty:
            frames.append(df)

    if not frames:
        raise RuntimeError(
            "No stay points found."
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )


def build_pois(
    stays: pd.DataFrame,
    precision: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    df = stays.copy()

    # -------------------------------------------------------------
    # Create deterministic spatial key.
    #
    # Example with precision=4:
    #
    # 39.986561 -> 39.9866
    # 116.324549 -> 116.3245
    # -------------------------------------------------------------

    df["poi_lat_key"] = df["latitude"].round(
        precision
    )

    df["poi_lon_key"] = df["longitude"].round(
        precision
    )

    # -------------------------------------------------------------
    # Each unique spatial key becomes one POI.
    # -------------------------------------------------------------

    keys = (
        df[
            [
                "poi_lat_key",
                "poi_lon_key",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "poi_lat_key",
                "poi_lon_key",
            ]
        )
        .reset_index(drop=True)
    )

    keys["poi_id"] = range(len(keys))

    df = df.merge(
        keys,
        on=[
            "poi_lat_key",
            "poi_lon_key",
        ],
        how="left",
    )

    df["poi_id"] = df["poi_id"].astype("int32")

    # -------------------------------------------------------------
    # Global POI profile
    # -------------------------------------------------------------

    poi_profile = (
        df.groupby("poi_id", sort=True)
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            num_checkins=("poi_id", "size"),
            num_users=("user_id", "nunique"),
        )
        .reset_index()
    )

    poi_profile["poi_id"] = (
        poi_profile["poi_id"].astype("int32")
    )

    # -------------------------------------------------------------
    # Remove helper columns.
    # -------------------------------------------------------------

    df = df.drop(
        columns=[
            "poi_lat_key",
            "poi_lon_key",
        ]
    )

    return df, poi_profile


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Build POI IDs from GeoLife stay points."
    )

    parser.add_argument(
        "--precision",
        type=int,
        default=4,
        help="Decimal precision for latitude/longitude. Default: 4",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("GeoLife POI Builder")
    print("=" * 70)
    print()

    print("Input:")
    print(INPUT_ROOT)

    print()

    print("Output:")
    print(OUTPUT_ROOT)

    print()

    print(
        f"Coordinate precision: {args.precision} decimals"
    )

    print()

    # -------------------------------------------------------------
    # Load
    # -------------------------------------------------------------

    print("Loading stay points...")

    stays = load_stay_points()

    print(
        f"Stay points loaded: {len(stays):,}"
    )

    # -------------------------------------------------------------
    # Build POIs
    # -------------------------------------------------------------

    checkins, poi_profile = build_pois(
        stays,
        precision=args.precision,
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------
    # Save check-ins
    # -------------------------------------------------------------

    checkins = checkins[
        [
            "user_id",
            "trajectory_id",
            "stay_index",
            "poi_id",
            "start_time",
            "end_time",
            "duration_minutes",
            "latitude",
            "longitude",
            "num_points",
        ]
    ].sort_values(
        [
            "user_id",
            "start_time",
        ]
    )

    checkin_file = (
        OUTPUT_ROOT
        / "poi_checkins.csv"
    )

    checkins.to_csv(
        checkin_file,
        index=False,
    )

    # -------------------------------------------------------------
    # Save POI profile
    # -------------------------------------------------------------

    poi_file = (
        OUTPUT_ROOT
        / "poi_profile.csv"
    )

    poi_profile.to_csv(
        poi_file,
        index=False,
    )

    # -------------------------------------------------------------
    # User summary
    # -------------------------------------------------------------

    user_summary = (
        checkins.groupby("user_id")
        .agg(
            checkins=("poi_id", "size"),
            unique_pois=("poi_id", "nunique"),
        )
        .reset_index()
    )

    user_file = (
        OUTPUT_ROOT
        / "user_poi_summary.csv"
    )

    user_summary.to_csv(
        user_file,
        index=False,
    )

    # -------------------------------------------------------------
    # Report
    # -------------------------------------------------------------

    print()
    print("=" * 70)
    print("POI construction complete")
    print("=" * 70)

    print(
        f"Users:        "
        f"{checkins['user_id'].nunique():,}"
    )

    print(
        f"Check-ins:    "
        f"{len(checkins):,}"
    )

    print(
        f"Unique POIs:  "
        f"{len(poi_profile):,}"
    )

    print()

    print("Most visited POIs:")
    print(
        poi_profile.nlargest(
            10,
            "num_checkins",
        ).to_string(index=False)
    )

    print()

    print("Files:")
    print(checkin_file)
    print(poi_file)
    print(user_file)


if __name__ == "__main__":
    main()