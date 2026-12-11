from pathlib import Path
from itertools import islice


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "geolife"


def find_data_directory(root: Path) -> Path:
    """
    Find the GeoLife/Data directory inside the extracted dataset.
    """

    candidates = list(root.rglob("Data"))

    if not candidates:
        raise FileNotFoundError(
            f"Could not find GeoLife 'Data' directory inside:\n{root}"
        )

    if len(candidates) > 1:
        print("Warning: multiple 'Data' directories found:")
        for candidate in candidates:
            print(f"  - {candidate}")

    return candidates[0]


def audit_geolife(data_dir: Path) -> None:
    print("=" * 70)
    print("CPF-POI GeoLife Dataset Audit")
    print("=" * 70)

    print(f"\nData directory:")
    print(data_dir)

    # ---------------------------------------------------------
    # 1. Find user directories
    # ---------------------------------------------------------

    user_dirs = sorted(
        [
            p
            for p in data_dir.iterdir()
            if p.is_dir() and p.name.isdigit()
        ],
        key=lambda p: int(p.name),
    )

    print(f"\nNumber of user directories: {len(user_dirs)}")

    if user_dirs:
        print(
            f"User ID range: "
            f"{user_dirs[0].name} -> {user_dirs[-1].name}"
        )

    # ---------------------------------------------------------
    # 2. Count trajectory files
    # ---------------------------------------------------------

    total_plt_files = 0

    user_statistics = []

    for user_dir in user_dirs:
        trajectory_dir = user_dir / "Trajectory"

        if not trajectory_dir.exists():
            plt_count = 0
        else:
            plt_count = len(
                list(trajectory_dir.glob("*.plt"))
            )

        total_plt_files += plt_count

        user_statistics.append(
            (user_dir.name, plt_count)
        )

    print(f"Total trajectory files (.plt): {total_plt_files}")

    # ---------------------------------------------------------
    # 3. Show first users
    # ---------------------------------------------------------

    print("\nFirst 10 users:")
    print("-" * 70)

    for user_id, trajectory_count in user_statistics[:10]:
        print(
            f"User {user_id:>3} | "
            f"Trajectories: {trajectory_count}"
        )

    # ---------------------------------------------------------
    # 4. Inspect one .plt file
    # ---------------------------------------------------------

    plt_files = list(data_dir.rglob("*.plt"))

    if not plt_files:
        print("\nNo .plt files found.")
        return

    sample_file = plt_files[0]

    print("\nSample trajectory:")
    print("-" * 70)
    print(sample_file)

    print("\nFirst 15 lines:")
    print("-" * 70)

    with sample_file.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as f:

        for line in islice(f, 15):
            print(line.rstrip())


if __name__ == "__main__":
    data_directory = find_data_directory(RAW_ROOT)
    audit_geolife(data_directory)