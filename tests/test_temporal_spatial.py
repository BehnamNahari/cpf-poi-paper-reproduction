import torch
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from datasets.poi_encoder import POIEncoder
from models.representation import RepresentationExtractor
from models.temporal_spatial import (
    TemporalSpatialFusion,
    TemporalSpatialWeighting,
)


def main():

    print("=" * 70)
    print("Temporal-Spatial Fusion Test")
    print("=" * 70)

    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("cpu")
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
        shuffle=True,
        num_workers=0,
    )

    (
        poi_ids,
        time_ids,
        timestamps,
        coordinates,
        targets,
    ) = next(iter(loader))

    poi_ids = poi_ids.to(device)
    time_ids = time_ids.to(device)
    timestamps = timestamps.to(device)
    coordinates = coordinates.to(device)

    representation_model = RepresentationExtractor(
        num_pois=encoder.num_pois,
        poi_embedding_dim=128,
        time_embedding_dim=128,
        hidden_dim=512,
    ).to(device)

    representation_model.eval()

    with torch.no_grad():
        hidden = representation_model(
            poi_ids=poi_ids,
            time_ids=time_ids,
        )

    print()
    print("GRU output:", hidden.shape)

    weighting = TemporalSpatialWeighting(
        beta=0.1,
        eta=1000.0,
    ).to(device)

    with torch.no_grad():
        weights = weighting(
            timestamps=timestamps,
            coordinates=coordinates,
        )

    print(
        "Weights:",
        weights.shape,
    )

    print()
    print("First sample weights:")
    print(weights[0])

    assert weights.shape == (
        20,
        20,
    )

    assert torch.isfinite(
        weights
    ).all()

    # We normalized the weights.
    assert torch.allclose(
        weights.sum(dim=1),
        torch.ones(
            20,
            device=device,
        ),
        atol=1e-5,
    )

    fusion = TemporalSpatialFusion()

    with torch.no_grad():
        fused = fusion(
            hidden=hidden,
            weights=weights,
        )

    print()
    print(
        "Fused representation:",
        fused.shape,
    )

    assert fused.shape == (
        20,
        512,
    )

    assert torch.isfinite(
        fused
    ).all()

    print()
    print("=" * 70)
    print("Temporal-Spatial Fusion test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
