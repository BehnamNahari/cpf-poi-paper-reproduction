from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from noise.location_noise import inject_noise_dataframe
from recovery.location_recovery import (
    build_candidate_noisy_dataset,
    load_poi_profile,
    recover_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKINS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "poi"
    / "poi_checkins.csv"
)
POI_PROFILE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "poi"
    / "poi_profile.csv"
)
OUTPUT_ROOT = PROJECT_ROOT / "data" / "noisy" / "geolife"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate GeoLife location noise and run local KNN recovery."
    )
    parser.add_argument(
        "--noise-type",
        choices=["distance", "random"],
        required=True,
    )
    parser.add_argument(
        "--radius-m",
        type=float,
        default=60.0,
        help="Random-noise radius. Paper: 60 m on GeoLife.",
    )
    parser.add_argument(
        "--zeta",
        type=float,
        default=None,
        help="Distance-noise parameter zeta from the paper.",
    )
    parser.add_argument(
        "--samples-per-poi",
        type=int,
        default=20,
        help="N* candidate noisy samples per POI. Explicit because paper does not specify N*.",
    )
    parser.add_argument(
        "--knn-k",
        type=int,
        default=15,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=5000,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not CHECKINS_FILE.exists():
        raise FileNotFoundError(f"Check-ins not found:\n{CHECKINS_FILE}")
    if not POI_PROFILE_FILE.exists():
        raise FileNotFoundError(f"POI profile not found:\n{POI_PROFILE_FILE}")

    if args.noise_type == "distance" and args.zeta is None:
        raise ValueError("--zeta is required for distance noise.")

    print("=" * 70)
    print("GeoLife Noise + Location Recovery")
    print("=" * 70)
    print(f"Noise type: {args.noise_type}")
    print(f"Check-ins: {CHECKINS_FILE}")
    print(f"POI profile: {POI_PROFILE_FILE}")
    print(f"Candidate samples per POI (N*): {args.samples_per_poi}")
    print(f"KNN k: {args.knn_k}")
    print(f"Seed: {args.seed}")

    checkins = pd.read_csv(CHECKINS_FILE)
    profile = load_poi_profile(POI_PROFILE_FILE)

    print(f"Check-ins: {len(checkins):,}")
    print(f"POIs: {len(profile):,}")

    noisy = inject_noise_dataframe(
        checkins,
        args.noise_type,
        seed=args.seed,
        radius_m=args.radius_m,
        zeta=args.zeta,
    )

    candidate = build_candidate_noisy_dataset(
        profile,
        args.noise_type,
        samples_per_poi=args.samples_per_poi,
        seed=args.seed,
        radius_m=args.radius_m,
        zeta=args.zeta,
    )

    print(f"Candidate noisy locations | I* = {len(candidate):,}")
    print("Running KNN recovery...")

    recovered = recover_dataframe(
        noisy,
        candidate,
        k=args.knn_k,
        query_batch_size=args.query_batch_size,
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    suffix = args.noise_type
    noisy_path = OUTPUT_ROOT / f"geolife_checkins_{suffix}_noise.csv.gz"
    candidate_path = OUTPUT_ROOT / f"geolife_candidates_{suffix}_noise.csv.gz"
    recovered_path = OUTPUT_ROOT / f"geolife_checkins_{suffix}_recovered.csv.gz"

    noisy.to_csv(noisy_path, index=False, compression="gzip")
    candidate.to_csv(candidate_path, index=False, compression="gzip")
    recovered.to_csv(recovered_path, index=False, compression="gzip")

    recovery_accuracy = (
        recovered["recovered_poi_id"].to_numpy()
        == recovered["poi_id"].to_numpy()
    ).mean()

    mean_recovery_distance = recovered[
        "recovery_knn_distance_m"
    ].mean()

    print()
    print("Recovery check against the known synthetic ground truth")
    print(f"POI recovery accuracy: {recovery_accuracy:.6f}")
    print(f"Mean nearest-candidate distance: {mean_recovery_distance:.3f} m")

    print()
    print("Saved:")
    print(noisy_path)
    print(candidate_path)
    print(recovered_path)


if __name__ == "__main__":
    main()
