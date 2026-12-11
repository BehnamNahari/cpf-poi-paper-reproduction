import torch
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from datasets.poi_encoder import POIEncoder
from models.representation import RepresentationExtractor


def main():

    print("=" * 70)
    print("Representation Extraction Test")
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
        timestamp_ids,
        coordinates,
        targets,
    ) = next(iter(loader))

    print()
    print("Input batch:")
    print("POI:", poi_ids.shape)
    print("Time:", time_ids.shape)
    print("Timestamp:", timestamp_ids.shape)
    print("Coordinates:", coordinates.shape)
    print("Target:", targets.shape)

    model = RepresentationExtractor(
        num_pois=encoder.num_pois,
        poi_embedding_dim=128,
        time_embedding_dim=128,
        hidden_dim=512,
    ).to(device)

    model.eval()

    with torch.no_grad():
        representation = model(
            poi_ids=poi_ids.to(device),
            time_ids=time_ids.to(device),
        )

    print()
    print(
        "Representation output:",
        representation.shape,
    )

    assert representation.shape == (
        20,
        20,
        512,
    )

    assert torch.isfinite(
        representation
    ).all()

    print()
    print("=" * 70)
    print("Representation test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
