from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "raw_points"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "stay_points"
)


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

EARTH_RADIUS_M = 6_371_000.0


# ---------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------

def haversine_distance_m(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """
    Compute great-circle distance between two GPS coordinates.

    Returns:
        Distance in meters.
    """

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2.0) ** 2
    )

    c = 2.0 * np.arcsin(np.sqrt(a))

    return float(EARTH_RADIUS_M * c)


# ---------------------------------------------------------------------
# Stay point extraction
# ---------------------------------------------------------------------

def extract_stay_points(
    trajectory: pd.DataFrame,
    distance_threshold_m: float,
    min_stay_minutes: float,
) -> list[dict]:
    """
    Extract stay points from one trajectory.

    A stay is detected when:
      1. GPS points remain within distance_threshold_m
         from the starting point.
      2. The elapsed time reaches min_stay_minutes.

    The representative location is the mean latitude/longitude
    of all GPS points belonging to the stay.
    """

    trajectory = trajectory.sort_values("timestamp").reset_index(drop=True)

    n = len(trajectory)

    if n < 2:
        return []

    latitudes = trajectory["latitude"].to_numpy(dtype=np.float64)
    longitudes = trajectory["longitude"].to_numpy(dtype=np.float64)

    timestamps = trajectory["timestamp"].to_numpy()

    stays: list[dict] = []

    i = 0
    stay_index = 0

    while i < n - 1:

        j = i + 1

        while j < n:

            distance = haversine_distance_m(
                latitudes[i],
                longitudes[i],
                latitudes[j],
                longitudes[j],
            )

            # We left the spatial radius before reaching
            # the minimum stay duration.
            if distance > distance_threshold_m:
                i += 1
                break

            duration_minutes = (
                (timestamps[j] - timestamps[i])
                / np.timedelta64(1, "m")
            )

            # Valid stay point found.
            if duration_minutes >= min_stay_minutes:

                stay_lat = float(np.mean(latitudes[i : j + 1]))
                stay_lon = float(np.mean(longitudes[i : j + 1]))

                stays.append(
                    {
                        "stay_index": stay_index,
                        "start_time": timestamps[i],
                        "end_time": timestamps[j],
                        "duration_minutes": float(duration_minutes),
                        "latitude": stay_lat,
                        "longitude": stay_lon,
                        "num_points": j - i + 1,
                    }
                )

                stay_index += 1

                # Continue after the detected stay.
                i = j + 1

                break

            j += 1

        else:
            # j reached the end of the trajectory.
            break

    return stays


# ---------------------------------------------------------------------
# Process one user
# ---------------------------------------------------------------------

def process_user(
    input_file: Path,
    output_file: Path,
    distance_threshold_m: float,
    min_stay_minutes: float,
) -> dict:

    df = pd.read_csv(
        input_file,
        dtype={
            "user_id": "string",
            "trajectory_id": "string",
            "latitude": "float64",
            "longitude": "float64",
            "altitude": "float32",
        },
        parse_dates=["timestamp"],
    )

    if df.empty:
        output_file.parent.mkdir(parents=True, exist_ok=True)

        pd.DataFrame(
            columns=[
                "user_id",
                "trajectory_id",
                "stay_index",
                "start_time",
                "end_time",
                "duration_minutes",
                "latitude",
                "longitude",
                "num_points",
            ]
        ).to_csv(output_file, index=False)

        return {
            "user_id": input_file.stem,
            "trajectories": 0,
            "gps_points": 0,
            "stay_points": 0,
        }

    user_id = str(df["user_id"].iloc[0])

    all_stays: list[dict] = []

    trajectory_count = 0

    # Preserve trajectory order.
    for trajectory_id, trajectory in df.groupby(
        "trajectory_id",
        sort=False,
    ):

        trajectory_count += 1

        stays = extract_stay_points(
            trajectory=trajectory,
            distance_threshold_m=distance_threshold_m,
            min_stay_minutes=min_stay_minutes,
        )

        for stay in stays:
            stay["user_id"] = user_id
            stay["trajectory_id"] = str(trajectory_id)

            all_stays.append(stay)

    # Reorder columns.
    result = pd.DataFrame(all_stays)

    if not result.empty:
        result = result[
            [
                "user_id",
                "trajectory_id",
                "stay_index",
                "start_time",
                "end_time",
                "duration_minutes",
                "latitude",
                "longitude",
                "num_points",
            ]
        ]

    output_file.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        output_file,
        index=False,
    )

    return {
        "user_id": user_id,
        "trajectories": trajectory_count,
        "gps_points": len(df),
        "stay_points": len(result),
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Extract stay points from parsed GeoLife trajectories."
    )

    parser.add_argument(
        "--max-users",
        type=int,
        default=3,
        help="Number of users to process. Default: 3",
    )

    parser.add_argument(
        "--distance-m",
        type=float,
        default=200.0,
        help="Stay-point spatial threshold in meters. Default: 200",
    )

    parser.add_argument(
        "--min-minutes",
        type=float,
        default=15.0,
        help="Minimum stay duration in minutes. Default: 15",
    )

    args = parser.parse_args()

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(
            f"Input directory not found:\n{INPUT_ROOT}"
        )

    user_files = sorted(INPUT_ROOT.glob("user_*.csv"))

    if not user_files:
        raise FileNotFoundError(
            f"No user CSV files found in:\n{INPUT_ROOT}"
        )

    if args.max_users > 0:
        user_files = user_files[: args.max_users]

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("GeoLife Stay Point Extraction")
    print("=" * 70)
    print()
    print(f"Input:")
    print(INPUT_ROOT)
    print()
    print(f"Output:")
    print(OUTPUT_ROOT)
    print()
    print(f"Users to process: {len(user_files)}")
    print(f"Distance threshold: {args.distance_m:.1f} m")
    print(f"Minimum stay duration: {args.min_minutes:.1f} min")
    print()

    summary = []

    for index, input_file in enumerate(user_files, start=1):

        output_file = OUTPUT_ROOT / input_file.name

        stats = process_user(
            input_file=input_file,
            output_file=output_file,
            distance_threshold_m=args.distance_m,
            min_stay_minutes=args.min_minutes,
        )

        summary.append(stats)

        print(
            f"[{index:03d}/{len(user_files):03d}] "
            f"User {stats['user_id']} | "
            f"Trajectories: {stats['trajectories']:,} | "
            f"GPS points: {stats['gps_points']:,} | "
            f"Stay points: {stats['stay_points']:,}"
        )

    summary_df = pd.DataFrame(summary)

    summary_file = OUTPUT_ROOT / "stay_point_summary.csv"

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    print()
    print("=" * 70)
    print("Stay point extraction complete")
    print("=" * 70)

    print(
        f"Users:       {len(summary_df):,}"
    )

    print(
        f"Trajectories: "
        f"{summary_df['trajectories'].sum():,}"
    )

    print(
        f"GPS points:   "
        f"{summary_df['gps_points'].sum():,}"
    )

    print(
        f"Stay points:  "
        f"{summary_df['stay_points'].sum():,}"
    )

    print()
    print(f"Summary:")
    print(summary_file)


if __name__ == "__main__":
    main()