from __future__ import annotations

from pathlib import Path

import numpy as np

from datasets.geolife import GeoLifeClientDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQUENCE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "noisy"
    / "geolife"
    / "sequences"
)


def main() -> None:
    files = [
        SEQUENCE_ROOT / "geolife_distance_recovered_sequences.npz",
        SEQUENCE_ROOT / "geolife_random_recovered_sequences.npz",
    ]

    for sequence_file in files:
        if not sequence_file.exists():
            raise FileNotFoundError(sequence_file)

        data = np.load(sequence_file)
        required = {
            "poi_sequences",
            "time_sequences",
            "timestamp_sequences",
            "targets",
        }
        missing = required - set(data.files)
        if missing:
            raise AssertionError(
                f"{sequence_file.name} missing keys: {sorted(missing)}"
            )

        dataset = GeoLifeClientDataset(
            user_id=0,
            mode="train",
            sequence_file=sequence_file,
        )

        if len(dataset) == 0:
            raise AssertionError(
                f"Client 000 is empty for {sequence_file.name}"
            )

        sample = dataset[0]
        poi_ids, time_ids, timestamps, coordinates, target = sample

        assert poi_ids.shape == (20,)
        assert time_ids.shape == (20,)
        assert timestamps.shape == (20,)
        assert coordinates.shape == (20, 2)
        assert target.ndim == 0

        assert np.isfinite(timestamps.numpy()).all()
        assert np.isfinite(coordinates.numpy()).all()

        print(
            f"{sequence_file.name}: "
            f"samples={len(dataset)}, "
            f"sample shapes OK"
        )

    print("Recovered sequence pipeline test PASSED")


if __name__ == "__main__":
    main()
