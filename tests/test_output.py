import torch
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from datasets.poi_encoder import POIEncoder

from models.output import OutputModule
from models.representation import RepresentationExtractor
from models.temporal_spatial import (
    TemporalSpatialFusion,
    TemporalSpatialWeighting,
)


def main():

    print("=" * 70)
    print("Local Output Module Test")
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
    targets = targets.to(device)

    # --------------------------------------------------
    # Representation
    # --------------------------------------------------

    representation_model = RepresentationExtractor(
        num_pois=encoder.num_pois,
        poi_embedding_dim=128,
        time_embedding_dim=128,
        hidden_dim=512,
    ).to(device)

    representation_model.eval()

    # --------------------------------------------------
    # Temporal-spatial weighting
    # --------------------------------------------------

    weighting = TemporalSpatialWeighting(
        beta=0.1,
        eta=1000.0,
    ).to(device)

    fusion = TemporalSpatialFusion()

    # --------------------------------------------------
    # Output module
    # --------------------------------------------------

    output_model = OutputModule(
        num_pois=encoder.num_pois,
        hidden_dim=512,
        poi_coordinates=encoder.coordinates,
    ).to(device)

    output_model.eval()

    # --------------------------------------------------
    # Full forward
    # --------------------------------------------------

    with torch.no_grad():

        hidden = representation_model(
            poi_ids=poi_ids,
            time_ids=time_ids,
        )

        weights = weighting(
            timestamps=timestamps,
            coordinates=coordinates,
        )

        fused = fusion(
            hidden=hidden,
            weights=weights,
        )

        current_coordinates = (
            coordinates[:, -1, :]
        )

        logits = output_model(
            representation=fused,
            current_coordinates=current_coordinates,
        )

    # --------------------------------------------------
    # Shapes
    # --------------------------------------------------

    print()
    print("GRU:", hidden.shape)
    print("Weights:", weights.shape)
    print("Fused:", fused.shape)
    print("Logits:", logits.shape)

    # --------------------------------------------------
    # Assertions
    # --------------------------------------------------

    assert hidden.shape == (
        20,
        20,
        512,
    )

    assert weights.shape == (
        20,
        20,
    )

    assert fused.shape == (
        20,
        512,
    )

    assert logits.shape == (
        20,
        encoder.num_pois,
    )

    assert torch.isfinite(
        logits
    ).all()

    assert targets.min() >= 0
    assert targets.max() < encoder.num_pois

    print()
    print("=" * 70)
    print("Local Output Module test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
