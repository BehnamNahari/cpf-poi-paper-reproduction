from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from datasets.poi_encoder import POIEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLIENT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "clients"
)

SEQUENCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "sequences"
    / "geolife_sequences.npz"
)


class GeoLifeClientDataset(Dataset):
    """
    GeoLife client dataset.

    Returns:

        poi_sequence
            [sequence_length]

        time_sequence
            [sequence_length]
            hour-of-week representation

        timestamp_sequence
            [sequence_length]
            real timestamps in seconds

        coordinates
            [sequence_length, 2]
            [longitude, latitude]

        target
            scalar next-POI label

    Backward compatibility:
        Existing sequence files without a `coordinates` array continue to
        use the global POI profile coordinates, exactly as before.
        New noisy-location ablations can provide a `coordinates` array so
        that the model actually sees the noisy GPS coordinates.
    """

    def __init__(
        self,
        user_id: int,
        mode: str = "train",
        sequence_file: str | Path | None = None,
    ) -> None:

        if mode not in {"train", "test"}:
            raise ValueError("mode must be either 'train' or 'test'.")

        self.user_id = int(user_id)
        self.mode = mode

        if sequence_file is None:
            env_sequence_file = os.environ.get("CPF_SEQUENCE_FILE")
            sequence_file = (
                env_sequence_file
                if env_sequence_file
                else SEQUENCE_FILE
            )

        self.sequence_file = Path(sequence_file)

        split_file = (
            CLIENT_ROOT
            / mode
            / f"user_{self.user_id:03d}.csv"
        )

        if not split_file.exists():
            raise FileNotFoundError(
                f"Client split file not found:\n{split_file}"
            )

        if not self.sequence_file.exists():
            raise FileNotFoundError(
                f"Sequence file not found:\n{self.sequence_file}"
            )

        self.poi_encoder = POIEncoder()
        self.num_pois = self.poi_encoder.num_pois
        self.poi_coordinates = self.poi_encoder.coordinates
        self.metadata = pd.read_csv(split_file)

        if self.metadata.empty:
            self.poi_sequences = np.empty((0, 20), dtype=np.int64)
            self.time_sequences = np.empty((0, 20), dtype=np.int64)
            self.timestamp_sequences = np.empty((0, 20), dtype=np.float64)
            self.coordinates = np.empty((0, 20, 2), dtype=np.float32)
            self.targets = np.empty((0,), dtype=np.int64)
            return

        with np.load(self.sequence_file) as data:
            required_keys = {
                "poi_sequences",
                "time_sequences",
                "timestamp_sequences",
                "targets",
            }
            missing_keys = required_keys - set(data.files)
            if missing_keys:
                raise RuntimeError(
                    "Sequence file is missing required keys: "
                    f"{missing_keys}"
                )

            sample_ids = self.metadata["sample_id"].to_numpy(dtype=np.int64)
            self.poi_sequences = data["poi_sequences"][sample_ids]
            self.time_sequences = data["time_sequences"][sample_ids]
            self.timestamp_sequences = data["timestamp_sequences"][sample_ids]
            self.targets = data["targets"][sample_ids]

            if "coordinates" in data.files:
                coordinates = data["coordinates"][sample_ids]
                if coordinates.ndim != 3 or coordinates.shape[-1] != 2:
                    raise RuntimeError(
                        "Sequence-file coordinates must have shape "
                        "[samples, sequence_length, 2]. "
                        f"Got {coordinates.shape}."
                    )
                self.coordinates = np.asarray(
                    coordinates,
                    dtype=np.float32,
                )
                self._use_sequence_coordinates = True
            else:
                self.coordinates = np.empty(
                    (len(sample_ids), self.poi_sequences.shape[1], 2),
                    dtype=np.float32,
                )
                self._use_sequence_coordinates = False

        # Convert original POI IDs to dense embedding indices.
        self.poi_sequences = self.poi_encoder.encode(self.poi_sequences)
        self.targets = self.poi_encoder.encode(self.targets)

        if not self._use_sequence_coordinates:
            self.coordinates = np.asarray(
                self.poi_coordinates[self.poi_sequences],
                dtype=np.float32,
            )

        if not np.isfinite(self.coordinates).all():
            raise RuntimeError(
                f"Coordinates contain non-finite values in {self.sequence_file}"
            )

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        poi_sequence = torch.tensor(
            self.poi_sequences[index],
            dtype=torch.long,
        )
        time_sequence = torch.tensor(
            self.time_sequences[index],
            dtype=torch.long,
        )
        timestamp_sequence = torch.tensor(
            self.timestamp_sequences[index],
            dtype=torch.float64,
        )
        coordinates = torch.tensor(
            self.coordinates[index],
            dtype=torch.float32,
        )
        target = torch.tensor(
            self.targets[index],
            dtype=torch.long,
        )

        return (
            poi_sequence,
            time_sequence,
            timestamp_sequence,
            coordinates,
            target,
        )


def create_client_dataloader(
    user_id: int,
    mode: str = "train",
    batch_size: int = 20,
    shuffle: bool | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    dataset = GeoLifeClientDataset(user_id=user_id, mode=mode)
    if shuffle is None:
        shuffle = mode == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
