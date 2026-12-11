from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def percentile_text(s: pd.Series) -> str:
    if s.empty:
        return "n/a"
    q = s.quantile([0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0])
    return (
        f"min={q.iloc[0]:.2f}, p25={q.iloc[1]:.2f}, "
        f"median={q.iloc[2]:.2f}, p75={q.iloc[3]:.2f}, "
        f"p90={q.iloc[4]:.2f}, p95={q.iloc[5]:.2f}, "
        f"p99={q.iloc[6]:.2f}, max={q.iloc[7]:.2f}"
    )


def audit_sequences(sequence_file: Path) -> dict:
    data = np.load(sequence_file, allow_pickle=False)

    required = [
        "poi_sequences",
        "time_sequences",
        "timestamp_sequences",
        "targets",
    ]
    missing = [x for x in required if x not in data]
    if missing:
        raise ValueError(
            f"Sequence file is missing arrays: {missing}. "
            f"Available: {list(data.files)}"
        )

    poi = data["poi_sequences"]
    time = data["time_sequences"]
    ts = data["timestamp_sequences"]
    targets = data["targets"]

    n = len(targets)

    print("\n[SEQUENCE FILE]")
    print(f"file: {sequence_file}")
    print(f"arrays: {list(data.files)}")
    print(f"poi shape: {poi.shape}")
    print(f"time shape: {time.shape}")
    print(f"timestamp shape: {ts.shape}")
    print(f"targets shape: {targets.shape}")

    checks = {
        "same number of samples": (
            len(poi) == len(time) == len(ts) == len(targets)
        ),
        "sequence length=20": (
            poi.ndim == 2 and poi.shape[1] == 20
            and time.ndim == 2 and time.shape[1] == 20
            and ts.ndim == 2 and ts.shape[1] == 20
        ),
        "finite timestamps": bool(np.isfinite(ts).all()),
    }

    for name, ok in checks.items():
        print(f"{name}: {'PASS' if ok else 'FAIL'}")

    if ts.ndim == 2 and ts.shape[1] == 20 and len(ts):
        dt = np.diff(ts, axis=1)
        non_decreasing = bool((dt >= 0).all())
        strict_fraction = float((dt > 0).mean()) if dt.size else 0.0

        print(
            "timestamp order within sequences: "
            + ("PASS" if non_decreasing else "FAIL")
        )
        print(f"fraction of strictly increasing adjacent timestamps: {strict_fraction:.6f}")

        flat_dt_hours = dt.reshape(-1) / 3600.0
        flat_dt_hours = flat_dt_hours[np.isfinite(flat_dt_hours)]

        if flat_dt_hours.size:
            print(
                "adjacent timestamp gap (hours): "
                + percentile_text(pd.Series(flat_dt_hours))
            )

            for threshold in [1, 6, 24, 72, 24 * 7, 24 * 30]:
                fraction = float((flat_dt_hours > threshold).mean())
                print(
                    f"adjacent gaps > {threshold:g}h: "
                    f"{fraction:.4%}"
                )

    return {
        "samples": n,
        "sequence_length": int(poi.shape[1]) if poi.ndim == 2 else None,
    }


def audit_checkins(checkins_file: Path) -> pd.DataFrame:
    df = pd.read_csv(checkins_file)

    required = {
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
    }

    print("\n[CHECK-IN TABLE]")
    print(f"file: {checkins_file}")
    print(f"rows: {len(df):,}")
    print(f"columns: {list(df.columns)}")
    print(f"missing required columns: {sorted(required - set(df.columns))}")

    if not required.issubset(df.columns):
        return df

    dup = int(df.duplicated().sum())
    print(f"exact duplicate rows: {dup:,}")

    print(f"users: {df['user_id'].nunique():,}")
    print(f"trajectories: {df['trajectory_id'].nunique():,}")
    print(f"POIs: {df['poi_id'].nunique():,}")

    durations = pd.to_numeric(
        df["duration_minutes"], errors="coerce"
    ).dropna()

    print("duration_minutes:", percentile_text(durations))
    print(
        "duration < 15 min: "
        f"{(durations < 15).mean():.4%}"
    )

    lat = pd.to_numeric(df["latitude"], errors="coerce")
    lon = pd.to_numeric(df["longitude"], errors="coerce")

    print(
        f"latitude range: {lat.min():.8f} .. {lat.max():.8f}"
    )
    print(
        f"longitude range: {lon.min():.8f} .. {lon.max():.8f}"
    )

    bad_coord = (
        lat.isna() | lon.isna()
        | (lat.abs() > 90)
        | (lon.abs() > 180)
    )
    print(
        f"invalid coordinates: {int(bad_coord.sum()):,}"
    )

    start = pd.to_datetime(
        df["start_time"], errors="coerce"
    )
    end = pd.to_datetime(
        df["end_time"], errors="coerce"
    )

    print(
        f"invalid start_time: {int(start.isna().sum()):,}"
    )
    print(
        f"invalid end_time: {int(end.isna().sum()):,}"
    )
    print(
        f"end before start: {int((end < start).sum()):,}"
    )

    # Per-user ordered check-in gap analysis.
    temp = df.assign(_start=start).sort_values(
        ["user_id", "_start", "trajectory_id", "stay_index"]
    )

    gaps = (
        temp.groupby("user_id")["_start"]
        .diff()
        .dt.total_seconds()
        .div(3600.0)
        .dropna()
    )

    print("\nPer-user consecutive check-in gap (hours):")
    print(percentile_text(gaps))

    for threshold in [6, 24, 72, 24 * 7, 24 * 30]:
        print(
            f"gaps > {threshold:g}h: "
            f"{(gaps > threshold).mean():.4%}"
        )

    user_stats = (
        df.groupby("user_id")
        .agg(
            checkins=("poi_id", "size"),
            unique_pois=("poi_id", "nunique"),
            trajectories=("trajectory_id", "nunique"),
            total_points=("num_points", "sum"),
            mean_duration_min=("duration_minutes", "mean"),
        )
        .sort_values("checkins")
    )

    print("\nPer-user check-in count:")
    print(percentile_text(user_stats["checkins"]))

    print("Per-user unique POIs:")
    print(percentile_text(user_stats["unique_pois"]))

    print("Users by check-in count:")
    bins = [-1, 4, 19, 49, 99, 499, 999999999]
    labels = ["0-4", "5-19", "20-49", "50-99", "100-499", "500+"]
    counts = pd.cut(
        user_stats["checkins"],
        bins=bins,
        labels=labels,
    ).value_counts().sort_index()

    for label, count in counts.items():
        print(f"  {label:>7}: {int(count):3d} users")

    return df


def audit_client_splits(root: Path) -> pd.DataFrame:
    train_root = root / "data" / "processed" / "geolife" / "clients" / "train"
    test_root = root / "data" / "processed" / "geolife" / "clients" / "test"

    rows = []

    for path in sorted(train_root.glob("user_*.csv")):
        try:
            user_id = int(path.stem.split("_")[1])
        except (IndexError, ValueError):
            continue

        train_df = pd.read_csv(path)
        test_path = test_root / path.name
        test_df = (
            pd.read_csv(test_path)
            if test_path.exists()
            else pd.DataFrame()
        )

        rows.append(
            {
                "user_id": user_id,
                "train_samples": len(train_df),
                "test_samples": len(test_df),
            }
        )

    split = pd.DataFrame(rows)

    print("\n[CLIENT SPLITS]")
    print(f"train client files: {len(list(train_root.glob('user_*.csv'))):,}")
    print(f"test client files: {len(list(test_root.glob('user_*.csv'))):,}")

    if split.empty:
        print("No train client files found.")
        return split

    print(f"users with train files: {len(split):,}")
    print(f"total train samples: {split['train_samples'].sum():,}")
    print(f"total test samples: {split['test_samples'].sum():,}")

    no_train = split[split["train_samples"] == 0]
    no_test = split[split["test_samples"] == 0]

    print(f"users with 0 train samples: {len(no_train):,}")
    print(f"users with 0 test samples: {len(no_test):,}")

    print("train-sample distribution:")
    print(percentile_text(split["train_samples"]))

    print("test-sample distribution:")
    print(percentile_text(split["test_samples"]))

    return split


def audit_cross_consistency(
    checkins: pd.DataFrame,
    split: pd.DataFrame,
    sequence_info: dict,
) -> None:
    print("\n[CROSS-CONSISTENCY]")

    if not split.empty and "user_id" in checkins.columns:
        checkin_users = set(checkins["user_id"].astype(int).unique())
        split_users = set(split["user_id"].astype(int).unique())

        missing_in_split = sorted(checkin_users - split_users)
        extra_in_split = sorted(split_users - checkin_users)

        print(
            "check-in users missing from client split: "
            f"{len(missing_in_split)}"
        )
        print(
            "client-split users absent from check-ins: "
            f"{len(extra_in_split)}"
        )

    if not split.empty:
        total_split = int(
            split["train_samples"].sum()
            + split["test_samples"].sum()
        )
        print(
            f"train+test sample count: {total_split:,}"
        )
        print(
            f"sequence-file sample count: {sequence_info['samples']:,}"
        )
        print(
            "split/sequence sample count match: "
            + (
                "PASS"
                if total_split == sequence_info["samples"]
                else "FAIL"
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit the current GeoLife/CPF-POI data pipeline."
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="CPF-POI project root.",
    )
    parser.add_argument(
        "--checkins",
        default="data/processed/geolife/poi/poi_checkins.csv",
    )
    parser.add_argument(
        "--sequence-file",
        default=(
            "data/noisy/geolife/sequences/"
            "geolife_distance_recovered_sequences.npz"
        ),
    )
    args = parser.parse_args()

    root = Path(args.project_root).resolve()

    checkins_file = resolve(root, args.checkins)
    sequence_file = resolve(root, args.sequence_file)

    print("=" * 78)
    print("CPF-POI GeoLife Data Pipeline Audit")
    print("=" * 78)
    print(f"Project root: {root}")

    if not checkins_file.exists():
        raise FileNotFoundError(f"Check-in file not found: {checkins_file}")
    if not sequence_file.exists():
        raise FileNotFoundError(f"Sequence file not found: {sequence_file}")

    checkins = audit_checkins(checkins_file)
    sequence_info = audit_sequences(sequence_file)
    split = audit_client_splits(root)

    if not split.empty and not checkins.empty:
        audit_cross_consistency(
            checkins,
            split,
            sequence_info,
        )

    print("\n" + "=" * 78)
    print("Audit finished")
    print("=" * 78)


if __name__ == "__main__":
    main()
