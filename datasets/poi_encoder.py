from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

POI_PROFILE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "poi"
    / "poi_profile.csv"
)


class POIEncoder:
    """
    Maps original POI IDs to dense integer indices
    suitable for PyTorch Embedding layers.

    Also stores the geographic coordinates of each POI.
    """

    def __init__(
        self,
        poi_profile_file: str | Path = POI_PROFILE_FILE,
    ) -> None:

        self.poi_profile_file = Path(poi_profile_file)

        if not self.poi_profile_file.exists():
            raise FileNotFoundError(
                f"POI profile not found:\n{self.poi_profile_file}"
            )

        df = pd.read_csv(self.poi_profile_file)

        required_columns = {
            "poi_id",
            "latitude",
            "longitude",
        }

        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns in POI profile: {missing}"
            )

        # Keep a deterministic ordering.
        df = df.sort_values("poi_id").reset_index(drop=True)

        self.num_pois = len(df)

        # Original POI ID -> dense index
        self.id_to_index = {
            int(poi_id): index
            for index, poi_id in enumerate(df["poi_id"])
        }

        # Dense index -> original POI ID
        self.index_to_id = {
            index: int(poi_id)
            for index, poi_id in enumerate(df["poi_id"])
        }

        # Coordinates indexed by dense POI index.
        # Order: [longitude, latitude]
        self.coordinates = df[
            ["longitude", "latitude"]
        ].to_numpy(dtype=np.float32)

    def encode(self, poi_ids: np.ndarray) -> np.ndarray:
        """
        Convert original POI IDs to dense indices.
        """

        poi_ids = np.asarray(poi_ids)

        encoded = np.empty(
            poi_ids.shape,
            dtype=np.int64,
        )

        for position, poi_id in np.ndenumerate(poi_ids):
            poi_id = int(poi_id)

            if poi_id not in self.id_to_index:
                raise KeyError(
                    f"Unknown POI ID: {poi_id}"
                )

            encoded[position] = self.id_to_index[poi_id]

        return encoded

    def decode(self, indices: np.ndarray) -> np.ndarray:
        """
        Convert dense indices back to original POI IDs.
        """

        indices = np.asarray(indices)

        decoded = np.empty(
            indices.shape,
            dtype=np.int64,
        )

        for position, index in np.ndenumerate(indices):
            index = int(index)

            if index not in self.index_to_id:
                raise KeyError(
                    f"Unknown POI index: {index}"
                )

            decoded[position] = self.index_to_id[index]

        return decoded

    def get_coordinates(
        self,
        indices: np.ndarray,
    ) -> np.ndarray:
        """
        Get [longitude, latitude] for dense POI indices.
        """

        indices = np.asarray(indices, dtype=np.int64)

        return self.coordinates[indices]