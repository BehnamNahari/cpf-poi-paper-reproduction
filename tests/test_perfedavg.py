from __future__ import annotations

import torch

from datasets.poi_encoder import POIEncoder
from federated.client import (
    train_client_perfedavg_from_global,
)
from models.cpf_poi import CPFPOIModel


def build_model() -> CPFPOIModel:

    encoder = POIEncoder()

    return CPFPOIModel(
        num_pois=encoder.num_pois,
        poi_coordinates=encoder.coordinates,
        poi_embedding_dim=128,
        time_embedding_dim=128,
        hidden_dim=512,
        temporal_decay=0.1,
        spatial_decay=1000.0,
    )


def main() -> None:

    print("=" * 70)
    print("Per-FedAvg Client Test")
    print("=" * 70)

    device = torch.device("cpu")

    model = build_model().to(device)

    before = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }

    update = train_client_perfedavg_from_global(
        global_model=model,
        user_id=0,
        device=device,
        local_epochs=1,
        batch_size=20,
        inner_learning_rate=1e-4,
        meta_learning_rate=1e-4,
    )

    assert update.num_samples > 0

    assert update.state_dict

    assert torch.isfinite(
        torch.tensor(update.train_loss)
    )

    changed = False

    for key, old_value in before.items():

        new_value = update.state_dict[key]

        if torch.is_floating_point(old_value):

            if not torch.equal(
                old_value,
                new_value,
            ):
                changed = True
                break

    assert changed, (
        "Model parameters did not change "
        "during Per-FedAvg training."
    )

    print(
        f"Client: {update.user_id:03d}"
    )

    print(
        f"Samples: {update.num_samples}"
    )

    print(
        f"Query loss: {update.train_loss:.6f}"
    )

    print()
    print("=" * 70)
    print("Per-FedAvg client test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()