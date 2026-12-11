from __future__ import annotations

import numpy as np
import pandas as pd

from datasets.build_recovered_sequences import build_recovered_sequences


def main() -> None:
    timestamps = pd.date_range(
        "2024-01-01 10:00:00",
        periods=25,
        freq="h",
    )

    checkins = pd.DataFrame(
        {
            "user_id": [0] * 25,
            "start_time": timestamps,
            "poi_id": np.arange(100, 125),
            "recovered_poi_id": np.arange(100, 125),
            "recovered_latitude": [35.0] * 25,
            "recovered_longitude": [51.0] * 25,
        }
    )

    metadata = pd.DataFrame(
        {
            "sample_id": list(range(5)),
            "user_id": [0] * 5,
            "target_time": timestamps[20:25],
        }
    )

    result = build_recovered_sequences(
        checkins,
        metadata,
        sequence_length=20,
    )

    assert result["poi_sequences"].shape == (5, 20)
    assert result["time_sequences"].shape == (5, 20)
    assert result["timestamp_sequences"].shape == (5, 20)
    assert result["targets"].shape == (5,)

    assert result["poi_sequences"][0, 0] == 100
    assert result["poi_sequences"][0, -1] == 119
    assert result["targets"][0] == 120
    assert result["poi_sequences"][4, 0] == 104
    assert result["targets"][4] == 124

    assert np.isfinite(result["timestamp_sequences"]).all()
    assert result["user_ids"].tolist() == [0, 0, 0, 0, 0]

    print("Recovered sequence builder test PASSED")


if __name__ == "__main__":
    main()
