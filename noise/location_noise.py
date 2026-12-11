from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import lambertw


NoiseType = Literal["distance", "random"]
EARTH_RADIUS_M = 6_371_000.0


def _offset_from_polar_noise(
    latitude_deg: np.ndarray,
    longitude_deg: np.ndarray,
    distance_m: np.ndarray,
    bearing_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply physically sized offsets expressed in metres.

    This helper is used by the random-noise generator, whose radius in the
    paper is specified as a geographical distance in metres. Coordinates in
    GeoLife are stored in degrees, so metre offsets must be converted.
    """
    latitude_rad = np.deg2rad(latitude_deg)
    north_m = distance_m * np.sin(bearing_rad)
    east_m = distance_m * np.cos(bearing_rad)

    delta_lat_rad = north_m / EARTH_RADIUS_M
    cos_lat = np.cos(latitude_rad)
    cos_lat = np.where(np.abs(cos_lat) < 1e-8, 1e-8, cos_lat)
    delta_lon_rad = east_m / (EARTH_RADIUS_M * cos_lat)

    return (
        latitude_deg + np.rad2deg(delta_lat_rad),
        longitude_deg + np.rad2deg(delta_lon_rad),
    )


def _haversine_distance_m(
    latitude_a: np.ndarray,
    longitude_a: np.ndarray,
    latitude_b: np.ndarray,
    longitude_b: np.ndarray,
) -> np.ndarray:
    """Return great-circle distance in metres, elementwise."""
    lat_a = np.deg2rad(np.asarray(latitude_a, dtype=np.float64))
    lon_a = np.deg2rad(np.asarray(longitude_a, dtype=np.float64))
    lat_b = np.deg2rad(np.asarray(latitude_b, dtype=np.float64))
    lon_b = np.deg2rad(np.asarray(longitude_b, dtype=np.float64))

    delta_lat = lat_b - lat_a
    delta_lon = lon_b - lon_a
    a = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin(delta_lon / 2.0) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def sample_random_distance(
    size: int,
    radius_m: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample radii for points uniformly distributed over a disk of radius R."""
    if size < 0:
        raise ValueError("size must be non-negative")
    if radius_m <= 0:
        raise ValueError("radius_m must be > 0")
    return radius_m * np.sqrt(rng.random(size))


def sample_distance_noise_radius(
    size: int,
    zeta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample the paper's Lambert-W distance-noise offset magnitude.

    The paper applies rho directly to latitude/longitude coordinates:
        lon' = lon + rho*cos(delta)
        lat' = lat + rho*sin(delta)
        rho = -(1/zeta) * (W_{-1}((p-1)/e) + 1)

    Because GeoLife's longitude/latitude columns are in degrees, this rho is
    applied as a coordinate-degree offset below. It must NOT be interpreted
    as metres and converted to degrees a second time. The resulting physical
    displacement is measured separately with the haversine formula.
    """
    if size < 0:
        raise ValueError("size must be non-negative")
    if zeta <= 0:
        raise ValueError("zeta must be > 0")

    p = rng.random(size)
    p = np.minimum(p, np.nextafter(1.0, 0.0))
    argument = (p - 1.0) / np.e
    rho_degrees = -(
        lambertw(argument, k=-1).real + 1.0
    ) / zeta
    rho_degrees = np.asarray(rho_degrees, dtype=np.float64)

    if not np.isfinite(rho_degrees).all():
        raise FloatingPointError(
            "Distance-noise sampling produced a non-finite radius."
        )
    return np.maximum(rho_degrees, 0.0)


def inject_coordinates(
    latitude: np.ndarray,
    longitude: np.ndarray,
    noise_type: NoiseType,
    rng: np.random.Generator,
    *,
    radius_m: float | None = None,
    zeta: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inject paper-style coordinate noise and report actual displacement.

    Returns `(noisy_latitude, noisy_longitude, displacement_m)`. The final
    array is always in metres, regardless of the parameterization used to
    generate the noise.
    """
    latitude = np.asarray(latitude, dtype=np.float64)
    longitude = np.asarray(longitude, dtype=np.float64)
    if latitude.shape != longitude.shape:
        raise ValueError("latitude and longitude must have the same shape")

    original_shape = latitude.shape
    latitude_flat = latitude.reshape(-1)
    longitude_flat = longitude.reshape(-1)
    size = latitude_flat.size
    bearing = rng.uniform(0.0, 2.0 * np.pi, size=size)

    if noise_type == "random":
        if radius_m is None:
            raise ValueError("radius_m is required for random noise")
        distance_m = sample_random_distance(size, radius_m, rng)
        noisy_latitude, noisy_longitude = _offset_from_polar_noise(
            latitude_deg=latitude_flat,
            longitude_deg=longitude_flat,
            distance_m=distance_m,
            bearing_rad=bearing,
        )

    elif noise_type == "distance":
        if zeta is None:
            raise ValueError("zeta is required for distance noise")
        rho_degrees = sample_distance_noise_radius(size, zeta, rng)
        # Match the paper's explicit lon/lat equation. Do not pass rho through
        # the metre-to-degree conversion used for random noise.
        noisy_longitude = longitude_flat + rho_degrees * np.cos(bearing)
        noisy_latitude = latitude_flat + rho_degrees * np.sin(bearing)

    else:
        raise ValueError(
            f"Unsupported noise_type={noise_type!r}. Use 'distance' or 'random'."
        )

    displacement_m = _haversine_distance_m(
        latitude_flat,
        longitude_flat,
        noisy_latitude,
        noisy_longitude,
    )
    return (
        noisy_latitude.reshape(original_shape),
        noisy_longitude.reshape(original_shape),
        displacement_m.reshape(original_shape),
    )


def inject_noise_dataframe(
    checkins: pd.DataFrame,
    noise_type: NoiseType,
    *,
    seed: int = 42,
    radius_m: float | None = None,
    zeta: float | None = None,
) -> pd.DataFrame:
    """Return check-ins with reproducible noisy coordinates.

    Original `poi_id` is kept as ground truth. Noisy POI IDs are deliberately
    assigned later from the perturbed coordinates for the `w/o LocRec`
    sequence builder; retaining this column is necessary for target labels and
    for measuring recovery accuracy.
    """
    required = {"latitude", "longitude"}
    missing = required - set(checkins.columns)
    if missing:
        raise ValueError(f"Missing required coordinate columns: {sorted(missing)}")

    result = checkins.copy()
    rng = np.random.default_rng(seed)
    noisy_lat, noisy_lon, distance_m = inject_coordinates(
        latitude=result["latitude"].to_numpy(dtype=np.float64),
        longitude=result["longitude"].to_numpy(dtype=np.float64),
        noise_type=noise_type,
        rng=rng,
        radius_m=radius_m,
        zeta=zeta,
    )
    result["latitude_noisy"] = noisy_lat
    result["longitude_noisy"] = noisy_lon
    result["noise_distance_m"] = distance_m
    result["noise_type"] = noise_type
    return result
