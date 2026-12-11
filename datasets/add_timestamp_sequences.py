from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SEQUENCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "sequences"
    / "geolife_sequences.npz"
)

METADATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "sequences"
    / "sequence_metadata.csv"
)

POI_CHECKINS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "poi"
    / "poi_checkins.csv"
)

SEQUENCE_LENGTH = 20


def main() -> None:

    print("=" * 70)
    print("Add Real Timestamp Sequences")
    print("=" * 70)

    # --------------------------------------------------
    # Check files
    # --------------------------------------------------

    if not SEQUENCE_FILE.exists():
        raise FileNotFoundError(
            f"Sequence file not found:\n{SEQUENCE_FILE}"
        )

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Sequence metadata not found:\n{METADATA_FILE}"
        )

    if not POI_CHECKINS_FILE.exists():
        raise FileNotFoundError(
            f"POI check-ins not found:\n{POI_CHECKINS_FILE}"
        )

    # --------------------------------------------------
    # Load sequence data
    # --------------------------------------------------

    print()
    print("Loading sequence data...")

    sequence_data = np.load(SEQUENCE_FILE)

    required_npz_keys = {
        "poi_sequences",
        "time_sequences",
        "targets",
        "user_ids",
        "target_times",
    }

    missing_keys = (
        required_npz_keys
        - set(sequence_data.files)
    )

    if missing_keys:
        raise ValueError(
            "Missing keys in sequence NPZ: "
            f"{missing_keys}"
        )

    # --------------------------------------------------
    # Load metadata
    # --------------------------------------------------

    metadata = pd.read_csv(
        METADATA_FILE,
        parse_dates=["target_time"],
    )

    # --------------------------------------------------
    # Load POI check-ins
    # --------------------------------------------------

    checkins = pd.read_csv(
        POI_CHECKINS_FILE,
    )

    required_columns = {
        "user_id",
        "trajectory_id",
        "stay_index",
        "poi_id",
        "start_time",
        "end_time",
    }

    missing_columns = (
        required_columns
        - set(checkins.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing columns in poi_checkins.csv: "
            f"{missing_columns}"
        )

    # Real timestamp.
    checkins["start_time"] = pd.to_datetime(
        checkins["start_time"]
    )

    checkins["end_time"] = pd.to_datetime(
        checkins["end_time"]
    )

    # --------------------------------------------------
    # Sort exactly by user and chronological order
    # --------------------------------------------------

    checkins = (
        checkins
        .sort_values(
            [
                "user_id",
                "start_time",
                "trajectory_id",
                "stay_index",
            ],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    metadata = (
        metadata
        .sort_values(
            "sample_id"
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # Basic consistency
    # --------------------------------------------------

    num_samples = len(metadata)

    if len(sequence_data["poi_sequences"]) != num_samples:
        raise ValueError(
            "Sequence NPZ and metadata have different "
            f"sample counts: "
            f"{len(sequence_data['poi_sequences'])} "
            f"vs {num_samples}"
        )

    print()
    print("Samples:", f"{num_samples:,}")
    print(
        "Users:",
        metadata["user_id"].nunique(),
    )

    # --------------------------------------------------
    # Allocate timestamp array
    # --------------------------------------------------

    timestamp_sequences = np.empty(
        (
            num_samples,
            SEQUENCE_LENGTH,
        ),
        dtype=np.float64,
    )

    # --------------------------------------------------
    # Process each user
    # --------------------------------------------------

    processed_samples = 0

    for user_id, user_metadata in metadata.groupby(
        "user_id",
        sort=False,
    ):

        user_id = int(user_id)

        user_metadata = (
            user_metadata
            .sort_values("sample_id")
            .reset_index(drop=True)
        )

        user_checkins = checkins[
            checkins["user_id"] == user_id
        ].copy()

        user_checkins = (
            user_checkins
            .sort_values(
                [
                    "start_time",
                    "trajectory_id",
                    "stay_index",
                ],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )

        # Number of samples generated by the
        # existing sequence builder.
        sample_count = len(user_metadata)

        # A sliding window of length 20 plus
        # one target requires at least 21 records.
        if len(user_checkins) < (
            sample_count + SEQUENCE_LENGTH
        ):
            raise ValueError(
                f"User {user_id:03d}: "
                f"check-ins={len(user_checkins)}, "
                f"samples={sample_count}. "
                "Not enough check-ins."
            )

        # --------------------------------------------------
        # Validate that sequence construction and the
        # underlying POI data agree.
        # --------------------------------------------------

        user_pois = user_checkins[
            "poi_id"
        ].to_numpy(dtype=np.int64)

        user_timestamps = (
        user_checkins["start_time"]
        .map(lambda x: x.timestamp())
        .to_numpy(dtype=np.float64)
        )

        for local_index in range(sample_count):

            sample_id = int(
                user_metadata.loc[
                    local_index,
                    "sample_id",
                ]
            )

            # ----------------------------------------------
            # Input sequence
            # ----------------------------------------------

            sequence_start = local_index

            sequence_end = (
                local_index
                + SEQUENCE_LENGTH
            )

            timestamp_sequences[
                sample_id
            ] = user_timestamps[
                sequence_start:sequence_end
            ]

            # ----------------------------------------------
            # Validate target POI
            # ----------------------------------------------

            metadata_target_poi = int(
                user_metadata.loc[
                    local_index,
                    "target_poi",
                ]
            )

            actual_target_poi = int(
                user_pois[
                    sequence_end
                ]
            )

            if metadata_target_poi != actual_target_poi:

                raise ValueError(
                    f"Target POI mismatch for "
                    f"user {user_id:03d}, "
                    f"sample {sample_id}:\n"
                    f"metadata = {metadata_target_poi}\n"
                    f"actual   = {actual_target_poi}"
                )

            # ----------------------------------------------
            # Validate target timestamp
            # ----------------------------------------------

            metadata_target_time = pd.Timestamp(
                user_metadata.loc[
                    local_index,
                    "target_time",
                ]
            )

            actual_target_time = pd.Timestamp(
                user_checkins.loc[
                    sequence_end,
                    "start_time",
                ]
            )

            if metadata_target_time != actual_target_time:

                raise ValueError(
                    f"Target timestamp mismatch for "
                    f"user {user_id:03d}, "
                    f"sample {sample_id}:\n"
                    f"metadata = {metadata_target_time}\n"
                    f"actual   = {actual_target_time}"
                )

            processed_samples += 1

        print(
            f"User {user_id:03d} | "
            f"samples={sample_count:,} | "
            f"check-ins={len(user_checkins):,}"
        )

    # --------------------------------------------------
    # Final validation
    # --------------------------------------------------

    if processed_samples != num_samples:
        raise RuntimeError(
            f"Processed {processed_samples} samples "
            f"but expected {num_samples}."
        )

    if not np.isfinite(
        timestamp_sequences
    ).all():
        raise RuntimeError(
            "Timestamp sequence contains "
            "non-finite values."
        )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    np.savez_compressed(
        SEQUENCE_FILE,
        poi_sequences=sequence_data[
            "poi_sequences"
        ],
        time_sequences=sequence_data[
            "time_sequences"
        ],
        timestamp_sequences=timestamp_sequences,
        targets=sequence_data[
            "targets"
        ],
        user_ids=sequence_data[
            "user_ids"
        ],
        target_times=sequence_data[
            "target_times"
        ],
    )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("Timestamp sequences added")
    print("=" * 70)

    print(
        "Shape:",
        timestamp_sequences.shape,
    )

    print(
        "First sequence timestamps:"
    )

    print(
        timestamp_sequences[0]
    )

    print()
    print("Saved to:")
    print(SEQUENCE_FILE)


if __name__ == "__main__":
    main()