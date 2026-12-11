from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from datasets.poi_encoder import POIEncoder
from models.cpf_poi import CPFPOIModel


def main() -> None:
    print("=" * 70)
    print("CPF-POI Local Model Test")
    print("=" * 70)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print()
    print("Device:", device)

    encoder = POIEncoder()

    dataset = GeoLifeClientDataset(
        user_id=0,
        mode="train",
    )

    loader = DataLoader(
        dataset,
        batch_size=20,
        shuffle=False,
        num_workers=0,
    )

    (
        poi_ids,
        time_ids,
        timestamps,
        coordinates,
        targets,
    ) = next(iter(loader))

    model = CPFPOIModel(
        num_pois=encoder.num_pois,
        poi_coordinates=encoder.coordinates,
        hidden_dim=512,
    ).to(device)

    model.eval()

    with torch.no_grad():
        logits = model(
            poi_ids=poi_ids.to(device),
            time_ids=time_ids.to(device),
            timestamps=timestamps.to(device),
            coordinates=coordinates.to(device),
        )

    print()
    print("POI:", poi_ids.shape)
    print("Time:", time_ids.shape)
    print("Timestamp:", timestamps.shape)
    print("Coordinates:", coordinates.shape)
    print("Target:", targets.shape)
    print("Logits:", logits.shape)

    assert logits.shape == (
        20,
        encoder.num_pois,
    )

    assert torch.isfinite(logits).all()

    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(
        logits,
        targets.to(device),
    )

    print("Initial loss:", f"{loss.item():.6f}")

    assert torch.isfinite(loss)
    assert loss.item() > 0.0

    print()
    print("=" * 70)
    print("CPF-POI Local Model test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
