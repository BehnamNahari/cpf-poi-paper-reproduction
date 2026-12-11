from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

EARTH_RADIUS_M = 6_371_000.0


REQUIRED_PROFILE_COLUMNS = {"poi_id", "latitude", "longitude"}


def load_poi_profile(path: str | Path) -> pd.DataFrame:
    """Load the global POI profile used to build the candidate set I*."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"POI profile not found: {path}")

    profile = pd.read_csv(path)
    missing = REQUIRED_PROFILE_COLUMNS - set(profile.columns)
    if missing:
        raise ValueError(
            f"POI profile is missing columns: {sorted(missing)}"
        )

    profile = profile[
        ["poi_id", "latitude", "longitude"]
    ].copy()
    profile["poi_id"] = profile["poi_id"].astype(np.int64)
    profile["latitude"] = profile["latitude"].astype(np.float64)
    profile["longitude"] = profile["longitude"].astype(np.float64)

    if profile["poi_id"].duplicated().any():
        raise ValueError("POI profile contains duplicate poi_id values.")

    return profile.reset_index(drop=True)


def _generate_candidate_locations(
    profile: pd.DataFrame,
    noise_type: str,
    *,
    samples_per_poi: int,
    seed: int,
    radius_m: float | None,
    zeta: float | None,
) -> pd.DataFrame:
    """Build the candidate noisy location set I* from the global profile."""
    from noise.location_noise import inject_coordinates

    if samples_per_poi <= 0:
        raise ValueError("samples_per_poi must be > 0")

    rng = np.random.default_rng(seed)
    count = len(profile) * samples_per_poi

    true_lat = np.repeat(
        profile["latitude"].to_numpy(dtype=np.float64),
        samples_per_poi,
    )
    true_lon = np.repeat(
        profile["longitude"].to_numpy(dtype=np.float64),
        samples_per_poi,
    )
    poi_ids = np.repeat(
        profile["poi_id"].to_numpy(dtype=np.int64),
        samples_per_poi,
    )

    noisy_lat, noisy_lon, distance = inject_coordinates(
        true_lat,
        true_lon,
        noise_type=noise_type,
        rng=rng,
        radius_m=radius_m,
        zeta=zeta,
    )

    return pd.DataFrame(
        {
            "poi_id": poi_ids,
            "latitude": true_lat,
            "longitude": true_lon,
            "noisy_latitude": noisy_lat,
            "noisy_longitude": noisy_lon,
            "noise_distance_m": distance,
        },
        index=pd.RangeIndex(count),
    )


def build_candidate_noisy_dataset(
    poi_profile: pd.DataFrame,
    noise_type: str,
    *,
    samples_per_poi: int = 20,
    seed: int = 42,
    radius_m: float | None = None,
    zeta: float | None = None,
) -> pd.DataFrame:
    """Public builder for candidate noisy dataset I*.

    The paper does not specify N*, the number of generated noisy samples
    per POI. Therefore it is exposed as an explicit parameter instead of
    hiding an implementation choice.
    """
    missing = REQUIRED_PROFILE_COLUMNS - set(poi_profile.columns)
    if missing:
        raise ValueError(
            f"POI profile is missing columns: {sorted(missing)}"
        )

    profile = poi_profile[
        ["poi_id", "latitude", "longitude"]
    ].copy()
    return _generate_candidate_locations(
        profile,
        noise_type,
        samples_per_poi=samples_per_poi,
        seed=seed,
        radius_m=radius_m,
        zeta=zeta,
    )


def _build_nearest_neighbors(candidate_locations: pd.DataFrame) -> NearestNeighbors:
    radians = np.deg2rad(
        candidate_locations[
            ["noisy_latitude", "noisy_longitude"]
        ].to_numpy(dtype=np.float64)
    )

    index = NearestNeighbors(
        metric="haversine",
        algorithm="ball_tree",
    )
    index.fit(radians)
    return index


def _majority_vote(values: np.ndarray) -> int:
    labels, counts = np.unique(values.astype(np.int64), return_counts=True)
    best_count = counts.max()
    # Deterministic tie-break: smallest POI id.
    return int(labels[counts == best_count].min())


def recover_coordinates(
    noisy_latitude: np.ndarray,
    noisy_longitude: np.ndarray,
    candidate_locations: pd.DataFrame,
    *,
    k: int = 15,
    query_batch_size: int = 5000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recover POIs and original coordinates using KNN over I*."""
    if k <= 0:
        raise ValueError("k must be > 0")
    if query_batch_size <= 0:
        raise ValueError("query_batch_size must be > 0")
    if candidate_locations.empty:
        raise ValueError("candidate_locations is empty")

    k = min(k, len(candidate_locations))

    required = {
        "poi_id",
        "latitude",
        "longitude",
        "noisy_latitude",
        "noisy_longitude",
    }
    missing = required - set(candidate_locations.columns)
    if missing:
        raise ValueError(
            f"Candidate dataset is missing columns: {sorted(missing)}"
        )

    candidate_poi = candidate_locations["poi_id"].to_numpy(dtype=np.int64)
    candidate_lat = candidate_locations["latitude"].to_numpy(dtype=np.float64)
    candidate_lon = candidate_locations["longitude"].to_numpy(dtype=np.float64)

    index = _build_nearest_neighbors(candidate_locations)

    noisy_latitude = np.asarray(noisy_latitude, dtype=np.float64)
    noisy_longitude = np.asarray(noisy_longitude, dtype=np.float64)

    if noisy_latitude.shape != noisy_longitude.shape:
        raise ValueError(
            "noisy_latitude and noisy_longitude must have the same shape"
        )

    recovered_poi = np.empty(noisy_latitude.size, dtype=np.int64)
    recovered_lat = np.empty(noisy_latitude.size, dtype=np.float64)
    recovered_lon = np.empty(noisy_latitude.size, dtype=np.float64)
    recovery_distance_m = np.empty(noisy_latitude.size, dtype=np.float64)

    for start in range(0, noisy_latitude.size, query_batch_size):
        end = min(start + query_batch_size, noisy_latitude.size)

        query_radians = np.deg2rad(
            np.column_stack(
                [
                    noisy_latitude[start:end],
                    noisy_longitude[start:end],
                ]
            )
        )

        distances_rad, indices = index.kneighbors(
            query_radians,
            n_neighbors=k,
            return_distance=True,
        )

        for local_row in range(end - start):
            row_index = start + local_row
            neighbor_indices = indices[local_row]
            poi_id = _majority_vote(candidate_poi[neighbor_indices])

            # The paper recovers the original POI and its original
            # coordinates, not the noisy coordinate of the neighbor.
            candidate_mask = candidate_poi[neighbor_indices] == poi_id
            chosen_indices = neighbor_indices[candidate_mask]
            chosen_distances = distances_rad[local_row][candidate_mask]

            best_local = int(np.argmin(chosen_distances))
            best_candidate = int(chosen_indices[best_local])

            recovered_poi[row_index] = poi_id
            recovered_lat[row_index] = candidate_lat[best_candidate]
            recovered_lon[row_index] = candidate_lon[best_candidate]
            recovery_distance_m[row_index] = (
                float(distances_rad[local_row].min()) * EARTH_RADIUS_M
            )

    return (
        recovered_poi,
        recovered_lat,
        recovered_lon,
        recovery_distance_m,
    )


def recover_dataframe(
    noisy_checkins: pd.DataFrame,
    candidate_locations: pd.DataFrame,
    *,
    k: int = 15,
    query_batch_size: int = 5000,
) -> pd.DataFrame:
    """Apply local KNN recovery to a noisy check-in dataframe."""
    required = {"latitude_noisy", "longitude_noisy"}
    missing = required - set(noisy_checkins.columns)
    if missing:
        raise ValueError(
            f"Noisy check-ins are missing columns: {sorted(missing)}"
        )

    result = noisy_checkins.copy()

    (
        recovered_poi,
        recovered_lat,
        recovered_lon,
        recovery_distance_m,
    ) = recover_coordinates(
        noisy_latitude=result["latitude_noisy"].to_numpy(dtype=np.float64),
        noisy_longitude=result["longitude_noisy"].to_numpy(dtype=np.float64),
        candidate_locations=candidate_locations,
        k=k,
        query_batch_size=query_batch_size,
    )

    result["recovered_poi_id"] = recovered_poi
    result["recovered_latitude"] = recovered_lat
    result["recovered_longitude"] = recovered_lon
    result["recovery_knn_distance_m"] = recovery_distance_m

    return result
