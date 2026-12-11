from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = (
    PROJECT_ROOT / "data" / "processed" / "geolife" / "sequences" / "sequence_metadata.csv"
)
DEFAULT_INPUT = (
    PROJECT_ROOT / "data" / "noisy" / "geolife" / "geolife_checkins_distance_recovered.csv.gz"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "noisy" / "geolife" / "sequences" / "geolife_distance_recovered_sequences_v2.npz"
)
SEQUENCE_LENGTH = 20


def _resolve_time_column(checkins: pd.DataFrame) -> str:
    if "timestamp" in checkins.columns:
        return "timestamp"
    if "start_time" in checkins.columns:
        return "start_time"
    raise ValueError(
        "Recovered check-ins must contain either 'timestamp' or 'start_time'. "
        f"Available columns: {list(checkins.columns)}"
    )


def hour_of_week(timestamps: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(timestamps)
    return dt.dt.dayofweek.to_numpy(dtype=np.int64) * 24 + dt.dt.hour.to_numpy(dtype=np.int64)


def build_recovered_sequences(
    checkins: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    sequence_length: int = SEQUENCE_LENGTH,
) -> dict[str, np.ndarray]:
    """Build recovery-based model inputs while preserving clean next-POI labels.

    `poi_sequences` and `coordinates` use the location recovery outputs for the
    historical window. `targets` always use the original `poi_id` at t+1. The
    target is known synthetic ground truth; using `recovered_poi_id` for the
    target would instead score the model against the recovery algorithm's own
    possible mistakes rather than the original next POI.
    """
    if sequence_length <= 0:
        raise ValueError("sequence_length must be > 0")

    time_column = _resolve_time_column(checkins)
    required_checkins = {
        "user_id", "poi_id", time_column, "recovered_poi_id",
        "recovered_latitude", "recovered_longitude",
    }
    missing = required_checkins - set(checkins.columns)
    if missing:
        raise ValueError(f"Recovered check-ins are missing columns: {sorted(missing)}")

    required_metadata = {"sample_id", "user_id", "target_time"}
    missing = required_metadata - set(metadata.columns)
    if missing:
        raise ValueError(f"Sequence metadata is missing columns: {sorted(missing)}")

    work = checkins.copy()
    work["user_id"] = work["user_id"].astype(np.int64)
    work["poi_id"] = work["poi_id"].astype(np.int64)
    work["recovered_poi_id"] = work["recovered_poi_id"].astype(np.int64)
    work[time_column] = pd.to_datetime(work[time_column])
    sort_columns = ["user_id", time_column]
    if "trajectory_id" in work.columns:
        sort_columns.append("trajectory_id")
    if "stay_index" in work.columns:
        sort_columns.append("stay_index")
    work = work.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)

    metadata = metadata.copy()
    metadata["sample_id"] = metadata["sample_id"].astype(np.int64)
    metadata["user_id"] = metadata["user_id"].astype(np.int64)
    metadata["target_time"] = pd.to_datetime(metadata["target_time"])
    metadata = metadata.sort_values("sample_id").reset_index(drop=True)
    if metadata.empty:
        raise ValueError("Sequence metadata is empty")

    n_samples = len(metadata)
    poi_sequences = np.empty((n_samples, sequence_length), dtype=np.int64)
    time_sequences = np.empty((n_samples, sequence_length), dtype=np.int64)
    timestamp_sequences = np.empty((n_samples, sequence_length), dtype=np.float64)
    coordinates = np.empty((n_samples, sequence_length, 2), dtype=np.float32)
    targets = np.empty(n_samples, dtype=np.int64)
    user_ids = metadata["user_id"].to_numpy(dtype=np.int64)
    target_times = metadata["target_time"].to_numpy()
    filled = np.zeros(n_samples, dtype=bool)

    for user_id, user_metadata in metadata.groupby("user_id", sort=False):
        user_id = int(user_id)
        user_metadata = user_metadata.sort_values("sample_id").reset_index(drop=True)
        user_checkins = work[work["user_id"] == user_id].copy()
        user_sort = [time_column]
        if "trajectory_id" in user_checkins.columns:
            user_sort.append("trajectory_id")
        if "stay_index" in user_checkins.columns:
            user_sort.append("stay_index")
        user_checkins = user_checkins.sort_values(user_sort, kind="mergesort").reset_index(drop=True)

        sample_count = len(user_metadata)
        required_count = sample_count + sequence_length
        if len(user_checkins) < required_count:
            raise ValueError(
                f"User {user_id:03d}: expected at least {required_count} check-ins, "
                f"got {len(user_checkins)}."
            )

        clean_poi_values = user_checkins["poi_id"].to_numpy(dtype=np.int64)
        recovered_poi_values = user_checkins["recovered_poi_id"].to_numpy(dtype=np.int64)
        timestamps = user_checkins[time_column]
        ts_seconds = timestamps.astype("int64").to_numpy(dtype=np.float64) / 1e9
        hours = hour_of_week(timestamps)
        recovered_coordinates = np.column_stack([
            user_checkins["recovered_longitude"].to_numpy(dtype=np.float32),
            user_checkins["recovered_latitude"].to_numpy(dtype=np.float32),
        ])

        for local_index, meta_row in user_metadata.iterrows():
            sample_id = int(meta_row["sample_id"])
            if sample_id < 0 or sample_id >= n_samples:
                raise ValueError(f"Invalid sample_id: {sample_id}")
            input_slice = slice(local_index, local_index + sequence_length)
            target_index = local_index + sequence_length

            poi_sequences[sample_id] = recovered_poi_values[input_slice]
            time_sequences[sample_id] = hours[input_slice]
            timestamp_sequences[sample_id] = ts_seconds[input_slice]
            coordinates[sample_id] = recovered_coordinates[input_slice]
            targets[sample_id] = clean_poi_values[target_index]
            filled[sample_id] = True

            expected_time = pd.Timestamp(meta_row["target_time"])
            actual_time = pd.Timestamp(timestamps.iloc[target_index])
            if expected_time != actual_time:
                raise ValueError(
                    f"User {user_id:03d}, sample {sample_id}: target_time mismatch: "
                    f"metadata={expected_time}, actual={actual_time}"
                )
            if "target_poi" in meta_row.index and int(meta_row["target_poi"]) != int(targets[sample_id]):
                raise ValueError(
                    f"User {user_id:03d}, sample {sample_id}: clean target POI mismatch: "
                    f"metadata={int(meta_row['target_poi'])}, actual={int(targets[sample_id])}"
                )

    if not filled.all():
        missing_ids = np.flatnonzero(~filled)
        raise RuntimeError(f"Not all samples were populated. Missing sample IDs: {missing_ids[:10]}")
    if not np.isfinite(timestamp_sequences).all():
        raise RuntimeError("Timestamp sequence contains non-finite values")
    if not np.isfinite(coordinates).all():
        raise RuntimeError("Recovered coordinates contain non-finite values")

    return {
        "poi_sequences": poi_sequences,
        "time_sequences": time_sequences,
        "timestamp_sequences": timestamp_sequences,
        "coordinates": coordinates,
        "targets": targets,
        "user_ids": user_ids,
        "target_times": target_times,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build recovered-input GeoLife sequences with clean target labels.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Recovered check-ins not found:\n{args.input}")
    if not args.metadata.is_file():
        raise FileNotFoundError(f"Sequence metadata not found:\n{args.metadata}")

    print("=" * 70)
    print("Build CPF-POI Recovered Sequences (clean target labels)")
    print("=" * 70)
    print(f"Input: {args.input}")
    print(f"Metadata: {args.metadata}")
    print(f"Output: {args.output}")
    print(f"Sequence length: {args.sequence_length}")

    checkins = pd.read_csv(args.input)
    metadata = pd.read_csv(args.metadata)
    sequences = build_recovered_sequences(checkins, metadata, sequence_length=args.sequence_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **sequences)
    print(f"Samples: {len(sequences['targets']):,}")
    print(f"Users: {len(np.unique(sequences['user_ids'])):,}")
    print(f"POI sequence shape: {sequences['poi_sequences'].shape}")
    print(f"Coordinates shape: {sequences['coordinates'].shape}")
    print(f"Targets shape: {sequences['targets'].shape}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
