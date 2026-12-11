from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from models.cpf_poi import CPFPOIModel
from training.local_train import train_one_epoch


@dataclass
class ClientUpdate:
    user_id: int
    num_samples: int
    state_dict: dict[str, torch.Tensor]
    train_loss: float


def build_client_loader(
    user_id: int,
    batch_size: int,
    sequence_file: str | Path,
    round_number: int = 0,
) -> DataLoader:
    dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="train",
        sequence_file=sequence_file,
    )

    if len(dataset) == 0:
        raise ValueError(
            f"User {user_id:03d} has no training samples."
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )


def train_client_from_global(
    global_model: CPFPOIModel,
    user_id: int,
    device: torch.device,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    sequence_file: str | Path,
    round_number: int = 0,
) -> ClientUpdate:
    """Train one client using an alternate sequence .npz file."""

    torch.manual_seed(42 + int(user_id)* 1000 + int(round_number))

    model = CPFPOIModel(
        num_pois=global_model.representation.poi_embedding.num_embeddings,
        poi_coordinates=global_model.output.poi_coordinates.detach().cpu(),
        poi_embedding_dim=global_model.representation.poi_embedding.embedding_dim,
        time_embedding_dim=global_model.representation.temporal_embedding.embedding.embedding_dim,
        hidden_dim=global_model.representation.gru.gru.hidden_size,
        temporal_decay=global_model.temporal_spatial.beta,
        spatial_decay=global_model.temporal_spatial.eta,
    ).to(device)

    model.load_state_dict(global_model.state_dict())

    loader = build_client_loader(
        user_id=user_id,
        batch_size=batch_size,
        sequence_file=sequence_file,
    )

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    loss = float("inf")
    model.train()

    for _ in range(local_epochs):
        loss = train_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    return ClientUpdate(
        user_id=user_id,
        num_samples=len(loader.dataset),
        state_dict=state,
        train_loss=loss,
    )
