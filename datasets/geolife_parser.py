from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "geolife"
)

PROCESSED_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "raw_points"
)


def find_data_directory(root: Path) -> Path:
    """Find the extracted GeoLife Data directory."""

    candidates = list(root.rglob("Data"))

    if not candidates:
        raise FileNotFoundError(
            f"Could not find GeoLife Data directory inside:\n{root}"
        )

    return candidates[0]


def parse_plt_file(
    plt_path: Path,
    user_id: int,
):
    """
    Parse one GeoLife .plt trajectory file.

    GeoLife files contain six header lines.
    Data rows contain:

    latitude,
    longitude,
    unused,
    altitude,
    date_as_number,
    date,
    time
    """

    trajectory_id = plt_path.stem

    with plt_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as file:

        # Skip the six header lines.
        for _ in range(6):
            next(file, None)

        for line_number, line in enumerate(file, start=7):

            line = line.strip()

            if not line:
                continue

            parts = line.split(",")

            if len(parts) < 7:
                continue

            try:
                latitude = float(parts[0])
                longitude = float(parts[1])
                altitude = float(parts[3])

                date_string = parts[5]
                time_string = parts[6]

                timestamp = datetime.strptime(
                    f"{date_string} {time_string}",
                    "%Y-%m-%d %H:%M:%S",
                )

            except (ValueError, IndexError):
                print(
                    f"Warning: invalid row in "
                    f"{plt_path} at line {line_number}"
                )
                continue

            # Basic geographic sanity check.
            if not (-90 <= latitude <= 90):
                continue

            if not (-180 <= longitude <= 180):
                continue

            yield {
                "user_id": user_id,
                "trajectory_id": trajectory_id,
                "latitude": latitude,
                "longitude": longitude,
                "altitude": altitude,
                "timestamp": timestamp.isoformat(
                    sep=" "
                ),
            }


def process_user(
    user_dir: Path,
) -> tuple[int, int]:

    user_id = int(user_dir.name)

    trajectory_dir = user_dir / "Trajectory"

    if not trajectory_dir.exists():
        return 0, 0

    plt_files = sorted(
        trajectory_dir.glob("*.plt")
    )

    output_path = (
        PROCESSED_ROOT
        / f"user_{user_id:03d}.csv"
    )

    rows_written = 0

    PROCESSED_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "user_id",
        "trajectory_id",
        "latitude",
        "longitude",
        "altitude",
        "timestamp",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:

        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for plt_path in plt_files:

            for row in parse_plt_file(
                plt_path,
                user_id,
            ):
                writer.writerow(row)
                rows_written += 1

    return len(plt_files), rows_written


def main():

    print("=" * 70)
    print("GeoLife Parser")
    print("=" * 70)

    data_dir = find_data_directory(
        RAW_ROOT
    )

    print(f"\nInput:")
    print(data_dir)

    print(f"\nOutput:")
    print(PROCESSED_ROOT)

    user_dirs = sorted(
        [
            p
            for p in data_dir.iterdir()
            if p.is_dir() and p.name.isdigit()
        ],
        key=lambda p: int(p.name),
    )

    print(
        f"\nUsers found: {len(user_dirs)}"
    )

    total_trajectories = 0
    total_points = 0

    for index, user_dir in enumerate(
        user_dirs,
        start=1,
    ):

        trajectory_count, point_count = (
            process_user(user_dir)
        )

        total_trajectories += trajectory_count
        total_points += point_count

        print(
            f"[{index:03d}/{len(user_dirs):03d}] "
            f"User {user_dir.name}: "
            f"{trajectory_count} trajectories, "
            f"{point_count:,} points"
        )

    print("\n" + "=" * 70)
    print("Parsing complete")
    print("=" * 70)

    print(
        f"Users:       {len(user_dirs)}"
    )

    print(
        f"Trajectories: {total_trajectories}"
    )

    print(
        f"GPS points:  {total_points:,}"
    )


if __name__ == "__main__":
    main()