from __future__ import annotations

import numpy as np
import pandas as pd

from datasets.build_noisy_sequences import build_noisy_sequences
from datasets.build_recovered_sequences import build_recovered_sequences
from noise.location_noise import inject_coordinates


def test_distance_noise_is_not_submillimetre_for_zeta_1e4() -> None:
    rng = np.random.default_rng(42)
    lat = np.full(2000, 39.9, dtype=np.float64)
    lon = np.full(2000, 116.4, dtype=np.float64)
    _, _, displacement_m = inject_coordinates(
        lat, lon, "distance", rng, zeta=10_000.0
    )
    median_m = float(np.median(displacement_m))
    # With rho added to degree-valued latitude/longitude as in the paper,
    # typical displacement should be tens of metres, not fractions of mm.
    assert 5.0 < median_m < 100.0, median_m


def _metadata(times: pd.Series, target_pois: list[int]) -> pd.DataFrame:
    return pd.DataFrame({
        "sample_id": list(range(len(times))),
        "user_id": [0] * len(times),
        "target_time": times,
        "target_poi": target_pois,
    })


def test_noisy_ablation_uses_noisy_ids_but_clean_targets() -> None:
    times = pd.date_range("2024-01-01", periods=4, freq="h")
    # POI 10 and 20 are close together. The first input coordinate is closer
    # to POI 20, despite the ground-truth poi_id being 10.
    checkins = pd.DataFrame({
        "user_id": [0, 0, 0, 0],
        "poi_id": [10, 10, 20, 20],
        "start_time": times,
        "latitude_noisy": [35.0, 35.0, 35.0, 35.0],
        "longitude_noisy": [51.00009, 51.00000, 51.00010, 51.00010],
    })
    profile = pd.DataFrame({
        "poi_id": [10, 20],
        "latitude": [35.0, 35.0],
        "longitude": [51.0, 51.0001],
    })
    metadata = _metadata(times[2:], [20, 20])
    result = build_noisy_sequences(checkins, metadata, poi_profile=profile, sequence_length=2)
    # sample 0 input starts near POI 20, not original POI 10; its target is
    # still the original POI at the target timestamp.
    assert result["poi_sequences"][0, 0] == 20
    assert result["targets"].tolist() == [20, 20]
    assert result["coordinates"].shape == (2, 2, 2)


def test_recovered_inputs_do_not_replace_ground_truth_target() -> None:
    times = pd.date_range("2024-01-01", periods=4, freq="h")
    checkins = pd.DataFrame({
        "user_id": [0, 0, 0, 0],
        "poi_id": [10, 10, 20, 20],
        "start_time": times,
        "recovered_poi_id": [20, 20, 10, 10],
        "recovered_latitude": [35.0, 35.0, 35.0, 35.0],
        "recovered_longitude": [51.0001, 51.0001, 51.0, 51.0],
    })
    metadata = _metadata(times[2:], [20, 20])
    result = build_recovered_sequences(checkins, metadata, sequence_length=2)
    assert result["poi_sequences"][0].tolist() == [20, 20]
    assert result["targets"].tolist() == [20, 20]
    assert result["coordinates"].shape == (2, 2, 2)


if __name__ == "__main__":
    test_distance_noise_is_not_submillimetre_for_zeta_1e4()
    test_noisy_ablation_uses_noisy_ids_but_clean_targets()
    test_recovered_inputs_do_not_replace_ground_truth_target()
    print("Pipeline protocol tests PASSED")
