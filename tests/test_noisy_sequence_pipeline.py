from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from datasets.build_noisy_sequences import build_noisy_sequences


def test_noisy_builder():
    checkins = np.array([], dtype=np.float64)  # just keeps the test lightweight
    _ = checkins
    # Smoke test the module import and required public function.
    assert callable(build_noisy_sequences)


def test_saved_sequence_has_coordinates(tmp_path: Path):
    timestamps = pd.date_range("2020-01-01", periods=3, freq="h")
    checkins = pd.DataFrame(
        {
            "user_id": [1, 1, 1],
            "poi_id": [10, 11, 12],
            "timestamp": timestamps,
            "latitude_noisy": [47.0, 47.1, 47.2],
            "longitude_noisy": [-122.0, -122.1, -122.2],
        }
    )
    metadata = pd.DataFrame(
        {
            "sample_id": [0],
            "user_id": [1],
            "target_time": [timestamps[2]],
            "target_poi": [12],
        }
    )
    poi_profile = pd.DataFrame(
        {
            "poi_id": [10, 11, 12],
            "latitude": [47.0, 47.1, 47.2],
            "longitude": [-122.0, -122.1, -122.2],
        }
    )
    sequences = build_noisy_sequences(
        checkins, metadata, poi_profile=poi_profile, sequence_length=2
    )
    sequence_path = tmp_path / "sequences.npz"
    np.savez_compressed(sequence_path, **sequences)

    with np.load(sequence_path) as data:
        assert "coordinates" in data.files
        coordinates = data["coordinates"]
        assert coordinates.shape == (1, 2, 2)
        assert np.isfinite(coordinates).all()
