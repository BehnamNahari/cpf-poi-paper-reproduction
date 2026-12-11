from __future__ import annotations

import numpy as np
import pandas as pd

from noise.location_noise import inject_noise_dataframe
from recovery.location_recovery import (
    build_candidate_noisy_dataset,
    recover_dataframe,
)


def main() -> None:
    profile = pd.DataFrame(
        {
            "poi_id": [0, 1],
            "latitude": [35.689500, 35.690500],
            "longitude": [51.389000, 51.390000],
        }
    )

    checkins = pd.DataFrame(
        {
            "user_id": [0, 0, 1, 1],
            "poi_id": [0, 0, 1, 1],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 08:00:00",
                    "2024-01-01 09:00:00",
                    "2024-01-01 08:00:00",
                    "2024-01-01 09:00:00",
                ]
            ),
            "latitude": [35.689500, 35.689500, 35.690500, 35.690500],
            "longitude": [51.389000, 51.389000, 51.390000, 51.390000],
        }
    )

    noisy = inject_noise_dataframe(
        checkins,
        "random",
        seed=42,
        radius_m=5.0,
    )

    assert np.isfinite(noisy[["latitude_noisy", "longitude_noisy"]]).all().all()
    assert noisy["noise_distance_m"].max() <= 5.0 + 1e-9

    candidate = build_candidate_noisy_dataset(
        profile,
        "random",
        samples_per_poi=200,
        seed=7,
        radius_m=5.0,
    )

    assert len(candidate) == 400
    assert candidate["poi_id"].nunique() == 2

    recovered = recover_dataframe(
        noisy,
        candidate,
        k=15,
        query_batch_size=2,
    )

    assert set(
        [
            "recovered_poi_id",
            "recovered_latitude",
            "recovered_longitude",
            "recovery_knn_distance_m",
        ]
    ).issubset(recovered.columns)

    # The two POIs are ~140 m apart, while the injected noise is <= 5 m.
    accuracy = (
        recovered["recovered_poi_id"].to_numpy()
        == recovered["poi_id"].to_numpy()
    ).mean()
    assert accuracy == 1.0

    print("Location noise + recovery test PASSED")


if __name__ == "__main__":
    main()
