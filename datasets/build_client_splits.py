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
    / "sequences"
    / "sequence_metadata.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "clients"
)


def load_metadata() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["target_time"],
    )

    if df.empty:
        raise RuntimeError(
            "Sequence metadata file is empty."
        )

    return df


def split_client_data(
    client_df: pd.DataFrame,
    test_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    client_df = client_df.sort_values(
        "target_time"
    ).reset_index(drop=True)

    n = len(client_df)

    ordered_indices = np.arange(n)

    # A client with one sample cannot have a test sample.
    # Keep the sample for training.
    if n == 1:

        train_idx = ordered_indices

        test_idx = np.array(
            [],
            dtype=np.int64,
        )

    else:

        split_index = int(
            n * (1.0 - test_ratio)
        )

        split_index = max(
            1,
            min(
                split_index,
                n - 1,
            ),
        )

        train_idx = ordered_indices[
            :split_index
        ]

        test_idx = ordered_indices[
            split_index:
        ]

    train_df = client_df.iloc[
        train_idx
    ].copy()

    test_df = client_df.iloc[
        test_idx
    ].copy()

    return train_df, test_df


def save_client_split(
    df: pd.DataFrame,
    output_dir: Path,
    user_id: int,
) -> None:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir
        / f"user_{user_id:03d}.csv"
    )

    df.to_csv(
        output_file,
        index=False,
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Build per-client train/test splits "
            "for GeoLife."
        )
    )

    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help=(
            "Fraction of each client's samples "
            "used for testing. Default: 0.2"
        ),
    )

    args = parser.parse_args()

    if not 0.0 < args.test_ratio < 1.0:
        raise ValueError(
            "test-ratio must be between 0 and 1."
        )

    print("=" * 70)
    print("GeoLife Client Split Builder")
    print("=" * 70)

    print()
    print("Input:")
    print(INPUT_FILE)

    print()
    print(
        f"Test ratio: {args.test_ratio}"
    )

    print()
    print("Loading sequence metadata...")

    df = load_metadata()

    clients = sorted(
        df["user_id"].unique()
    )

    print()
    print(
        f"Clients found: {len(clients)}"
    )

    train_root = (
        OUTPUT_ROOT / "train"
    )

    test_root = (
        OUTPUT_ROOT / "test"
    )

    # Remove old split files so that files from a
    # previous run cannot remain in the output.
    for root in [
        train_root,
        test_root,
    ]:

        root.mkdir(
            parents=True,
            exist_ok=True,
        )

        for old_file in root.glob(
            "user_*.csv"
        ):
            old_file.unlink()

    total_train = 0
    total_test = 0

    for user_id in clients:

        client_df = df[
            df["user_id"] == user_id
        ].copy()

        train_df, test_df = split_client_data(
            client_df,
            test_ratio=args.test_ratio,
        )

        save_client_split(
            train_df,
            train_root,
            int(user_id),
        )

        save_client_split(
            test_df,
            test_root,
            int(user_id),
        )

        total_train += len(train_df)
        total_test += len(test_df)

        print(
            f"User {int(user_id):03d} | "
            f"total={len(client_df):,} | "
            f"train={len(train_df):,} | "
            f"test={len(test_df):,}"
        )

    print()
    print("=" * 70)
    print("Client split complete")
    print("=" * 70)

    print(
        f"Clients:       {len(clients):,}"
    )

    print(
        f"Train samples: {total_train:,}"
    )

    print(
        f"Test samples:  {total_test:,}"
    )

    print(
        f"Total:         "
        f"{total_train + total_test:,}"
    )

    print()
    print("Train:")
    print(train_root)

    print()
    print("Test:")
    print(test_root)


if __name__ == "__main__":
    main()