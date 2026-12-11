from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "poi"
    / "poi_checkins.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "sequences"
)


def load_checkins() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=[
            "start_time",
            "end_time",
        ],
    )

    if df.empty:
        raise RuntimeError(
            "POI check-in file is empty."
        )

    # Make sure ordering is deterministic.
    df = df.sort_values(
        [
            "user_id",
            "trajectory_id",
            "start_time",
        ]
    ).reset_index(drop=True)

    return df


def hour_of_week(timestamp: pd.Timestamp) -> int:
    """
    Convert timestamp to [0, 167].

    Monday 00:00 -> 0
    Monday 01:00 -> 1
    ...
    Sunday 23:00 -> 167
    """

    return (
        timestamp.dayofweek * 24
        + timestamp.hour
    )


def build_sequences(
    df: pd.DataFrame,
    sequence_length: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Build sliding-window next-POI samples from the complete
    chronological history of each user.

    For each user:

        all stay points
              ↓
        sort chronologically
              ↓
        [p0 ... p19] -> p20
        [p1 ... p20] -> p21
        ...

    Sequence windows are NOT restricted to individual .plt files.
    """

    poi_sequences = []
    time_sequences = []
    targets = []
    user_ids = []
    target_trajectory_ids = []
    target_times = []

    # -------------------------------------------------------------
    # Group by USER, not by trajectory.
    # -------------------------------------------------------------

    groups = df.groupby(
        "user_id",
        sort=False,
    )

    for user_id, user_history in groups:

        user_history = user_history.sort_values(
            "start_time"
        ).reset_index(drop=True)

        # Need at least:
        #
        # 20 historical records + 1 target
        #
        if len(user_history) <= sequence_length:
            continue

        poi = user_history[
            "poi_id"
        ].to_numpy(
            dtype=np.int64
        )

        timestamps = user_history[
            "start_time"
        ]

        hours = np.array(
            [
                hour_of_week(ts)
                for ts in timestamps
            ],
            dtype=np.int64,
        )

        trajectory_ids = (
            user_history[
                "trajectory_id"
            ]
            .astype(str)
            .to_numpy()
        )

        # ---------------------------------------------------------
        # Sliding window
        # ---------------------------------------------------------

        for start in range(
            len(user_history) - sequence_length
        ):

            end = start + sequence_length

            input_poi = poi[
                start:end
            ]

            input_hours = hours[
                start:end
            ]

            target = poi[end]

            poi_sequences.append(
                input_poi
            )

            time_sequences.append(
                input_hours
            )

            targets.append(
                target
            )

            user_ids.append(
                int(user_id)
            )

            target_times.append(
                timestamps.iloc[end]
            )

            target_trajectory_ids.append(
                trajectory_ids[end]
            )

    if not poi_sequences:
        raise RuntimeError(
            "No sequences were generated."
        )

    return (
        np.asarray(
            poi_sequences,
            dtype=np.int64,
        ),
        np.asarray(
            time_sequences,
            dtype=np.int64,
        ),
        np.asarray(
            targets,
            dtype=np.int64,
        ),
        np.asarray(
            user_ids,
            dtype=np.int64,
        ),
        np.asarray(
            target_trajectory_ids,
            dtype=str,
        ),
        np.asarray(
            target_times,
            dtype="datetime64[ns]",
        ),
    )


def save_sequences(
    poi_sequences: np.ndarray,
    time_sequences: np.ndarray,
    targets: np.ndarray,
    user_ids: np.ndarray,
    trajectory_ids: np.ndarray,
    target_times: np.ndarray,
) -> None:

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    npz_file = (
        OUTPUT_ROOT
        / "geolife_sequences.npz"
    )

    np.savez_compressed(
        npz_file,
        poi_sequences=poi_sequences,
        time_sequences=time_sequences,
        targets=targets,
        user_ids=user_ids,
        target_times=target_times,
    )

    metadata = pd.DataFrame(
        {
            "sample_id": np.arange(
                len(targets),
                dtype=np.int64,
            ),
            "user_id": user_ids,
            "trajectory_id": trajectory_ids,
            "target_poi": targets,
            "target_time": target_times,
        }
    )

    metadata_file = (
        OUTPUT_ROOT
        / "sequence_metadata.csv"
    )

    metadata.to_csv(
        metadata_file,
        index=False,
    )

    print()
    print("Saved:")
    print(npz_file)
    print(metadata_file)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Build GeoLife next-POI sequences."
    )

    parser.add_argument(
        "--sequence-length",
        type=int,
        default=20,
        help="Historical sequence length. Default: 20",
    )

    args = parser.parse_args()

    if args.sequence_length <= 0:
        raise ValueError(
            "Sequence length must be positive."
        )

    print("=" * 70)
    print("GeoLife Sequence Builder")
    print("=" * 70)

    print()
    print("Input:")
    print(INPUT_FILE)

    print()
    print("Sequence length:")
    print(args.sequence_length)

    print()
    print("Loading POI check-ins...")

    df = load_checkins()

    print(
        f"Check-ins loaded: "
        f"{len(df):,}"
    )

    print(
        f"Users: "
        f"{df['user_id'].nunique():,}"
    )

    print(
        f"POIs: "
        f"{df['poi_id'].nunique():,}"
    )

    print()
    print("Building sequences...")

    (
        poi_sequences,
        time_sequences,
        targets,
        user_ids,
        trajectory_ids,
        target_times,
    ) = build_sequences(
        df,
        sequence_length=args.sequence_length,
    )

    print()
    print("=" * 70)
    print("Sequence construction complete")
    print("=" * 70)

    print(
        f"Samples:       {len(targets):,}"
    )

    print(
        f"Users used:    "
        f"{len(np.unique(user_ids)):,}"
    )

    print(
        f"Sequence shape: "
        f"{poi_sequences.shape}"
    )

    print(
        f"Time shape:     "
        f"{time_sequences.shape}"
    )

    print(
        f"Targets shape:  "
        f"{targets.shape}"
    )

    print()
    print("Example:")

    print(
        "Input POIs:   ",
        poi_sequences[0]
    )

    print(
        "Input hours:  ",
        time_sequences[0]
    )

    print(
        "Target POI:   ",
        targets[0]
    )

    print(
        "Target time:  ",
        target_times[0]
    )

    save_sequences(
        poi_sequences=poi_sequences,
        time_sequences=time_sequences,
        targets=targets,
        user_ids=user_ids,
        trajectory_ids=trajectory_ids,
        target_times=target_times,
    )


if __name__ == "__main__":
    main()