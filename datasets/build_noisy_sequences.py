from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = (
    PROJECT_ROOT / "data" / "processed" / "geolife" / "sequences" / "sequence_metadata.csv"
)
DEFAULT_INPUT = (
    PROJECT_ROOT / "data" / "noisy" / "geolife" / "geolife_checkins_distance_noise.csv.gz"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "noisy" / "geolife" / "sequences" / "geolife_distance_noisy_sequences_v2.npz"
)
DEFAULT_POI_PROFILE = (
    PROJECT_ROOT / "data" / "processed" / "geolife" / "poi" / "poi_profile.csv"
)
SEQUENCE_LENGTH = 20


def _resolve_time_column(checkins: pd.DataFrame) -> str:
    if "timestamp" in checkins.columns:
        return "timestamp"
    if "start_time" in checkins.columns:
        return "start_time"
    raise ValueError("No timestamp column found. Expected `timestamp` or `start_time`.")


def hour_of_week(timestamps: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(timestamps)
    return dt.dt.dayofweek.to_numpy(dtype=np.int64) * 24 + dt.dt.hour.to_numpy(dtype=np.int64)


def assign_noisy_poi_ids(
    latitude_noisy: np.ndarray,
    longitude_noisy: np.ndarray,
    poi_profile: pd.DataFrame,
    *,
    query_batch_size: int = 5000,
) -> np.ndarray:
    """Assign each perturbed coordinate the nearest *observed* POI ID.

    This is the raw noisy ID used by the `w/o LocRec` ablation. It is distinct
    from CPF-POI recovery: no synthetic candidate set I* and no majority vote
    over K neighbours are used here. Original POI IDs in `poi_id` must never be
    copied into the model input, because those IDs are ground-truth labels.
    """
    required = {"poi_id", "latitude", "longitude"}
    missing = required - set(poi_profile.columns)
    if missing:
        raise ValueError(f"POI profile is missing columns: {sorted(missing)}")
    if query_batch_size <= 0:
        raise ValueError("query_batch_size must be > 0")

    profile = poi_profile[["poi_id", "latitude", "longitude"]].copy()
    profile["poi_id"] = profile["poi_id"].astype(np.int64)
    profile = profile.drop_duplicates("poi_id").sort_values("poi_id").reset_index(drop=True)
    if profile.empty:
        raise ValueError("POI profile is empty")

    reference_radians = np.deg2rad(profile[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    query_lat = np.asarray(latitude_noisy, dtype=np.float64).reshape(-1)
    query_lon = np.asarray(longitude_noisy, dtype=np.float64).reshape(-1)
    if query_lat.shape != query_lon.shape:
        raise ValueError("Noisy latitude and longitude arrays must have the same shape")
    query_radians = np.deg2rad(np.column_stack([query_lat, query_lon]))

    nn = NearestNeighbors(n_neighbors=1, metric="haversine", algorithm="ball_tree")
    nn.fit(reference_radians)
    ids = np.empty(len(query_radians), dtype=np.int64)
    poi_ids = profile["poi_id"].to_numpy(dtype=np.int64)
    for start in range(0, len(query_radians), query_batch_size):
        end = min(start + query_batch_size, len(query_radians))
        _, indices = nn.kneighbors(query_radians[start:end], n_neighbors=1)
        ids[start:end] = poi_ids[indices[:, 0]]
    return ids


def build_noisy_sequences(
    checkins: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    poi_profile: pd.DataFrame | None = None,
    sequence_length: int = SEQUENCE_LENGTH,
) -> dict[str, np.ndarray]:
    """Build `w/o LocRec` sequences without leaking true historical POI IDs.

    Inputs use the ID of the nearest POI to each *noisy* coordinate. Targets
    stay the original `poi_id` at t+1 (ground truth). This makes noisy and
    recovered experiments share the same next-POI labels.
    """
    if sequence_length <= 0:
        raise ValueError("sequence_length must be > 0")
    if poi_profile is None:
        if not DEFAULT_POI_PROFILE.is_file():
            raise FileNotFoundError(
                "POI profile not found. Pass `poi_profile=` or create:\n"
                f"{DEFAULT_POI_PROFILE}"
            )
        poi_profile = pd.read_csv(DEFAULT_POI_PROFILE)

    time_column = _resolve_time_column(checkins)
    required = {"user_id", "poi_id", time_column, "latitude_noisy", "longitude_noisy"}
    missing = required - set(checkins.columns)
    if missing:
        raise ValueError(f"Noisy check-ins are missing columns: {sorted(missing)}")

    required_metadata = {"sample_id", "user_id", "target_time"}
    missing_metadata = required_metadata - set(metadata.columns)
    if missing_metadata:
        raise ValueError(f"Sequence metadata is missing columns: {sorted(missing_metadata)}")

    work = checkins.copy()
    work["user_id"] = work["user_id"].astype(np.int64)
    work["poi_id"] = work["poi_id"].astype(np.int64)
    work[time_column] = pd.to_datetime(work[time_column])
    sort_columns = ["user_id", time_column]
    if "trajectory_id" in work.columns:
        sort_columns.append("trajectory_id")
    if "stay_index" in work.columns:
        sort_columns.append("stay_index")
    work = work.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)

    # Derive noisy IDs from perturbed coordinates, not from ground-truth poi_id.
    work["noisy_poi_id"] = assign_noisy_poi_ids(
        work["latitude_noisy"].to_numpy(dtype=np.float64),
        work["longitude_noisy"].to_numpy(dtype=np.float64),
        poi_profile,
    )

    metadata = metadata.copy()
    metadata["sample_id"] = metadata["sample_id"].astype(np.int64)
    metadata["user_id"] = metadata["user_id"].astype(np.int64)
    metadata["target_time"] = pd.to_datetime(metadata["target_time"])
    metadata = metadata.sort_values("sample_id").reset_index(drop=True)

    n_samples = len(metadata)
    if n_samples == 0:
        raise ValueError("Sequence metadata is empty")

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

        noisy_poi_values = user_checkins["noisy_poi_id"].to_numpy(dtype=np.int64)
        ground_truth_poi_values = user_checkins["poi_id"].to_numpy(dtype=np.int64)
        timestamps = user_checkins[time_column]
        ts_seconds = timestamps.astype("int64").to_numpy(dtype=np.float64) / 1e9
        hours = hour_of_week(timestamps)
        noisy_coordinates = np.column_stack([
            user_checkins["longitude_noisy"].to_numpy(dtype=np.float32),
            user_checkins["latitude_noisy"].to_numpy(dtype=np.float32),
        ])

        for local_index, meta_row in user_metadata.iterrows():
            sample_id = int(meta_row["sample_id"])
            input_slice = slice(local_index, local_index + sequence_length)
            target_index = local_index + sequence_length
            poi_sequences[sample_id] = noisy_poi_values[input_slice]
            time_sequences[sample_id] = hours[input_slice]
            timestamp_sequences[sample_id] = ts_seconds[input_slice]
            coordinates[sample_id] = noisy_coordinates[input_slice]
            targets[sample_id] = ground_truth_poi_values[target_index]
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
        raise RuntimeError("Noisy coordinate sequence contains non-finite values")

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
    parser = argparse.ArgumentParser(description="Build `w/o LocRec` sequences from noisy GeoLife check-ins.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--poi-profile", type=Path, default=DEFAULT_POI_PROFILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for file_path, label in [
        (args.input, "Noisy check-ins"),
        (args.metadata, "Sequence metadata"),
        (args.poi_profile, "POI profile"),
    ]:
        if not file_path.is_file():
            raise FileNotFoundError(f"{label} not found:\n{file_path}")

    print("=" * 70)
    print("Build CPF-POI Noisy Sequences (w/o LocRec; clean target labels)")
    print("=" * 70)
    print(f"Input: {args.input}")
    print(f"Metadata: {args.metadata}")
    print(f"POI profile: {args.poi_profile}")
    print(f"Output: {args.output}")
    print(f"Sequence length: {args.sequence_length}")

    checkins = pd.read_csv(args.input)
    metadata = pd.read_csv(args.metadata)
    profile = pd.read_csv(args.poi_profile)
    sequences = build_noisy_sequences(
        checkins, metadata, poi_profile=profile, sequence_length=args.sequence_length
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **sequences)
    print(f"Samples: {len(sequences['targets']):,}")
    print(f"Users: {len(np.unique(sequences['user_ids'])):,}")
    print(f"POI sequence shape: {sequences['poi_sequences'].shape}")
    print(f"Coordinates shape: {sequences['coordinates'].shape}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
