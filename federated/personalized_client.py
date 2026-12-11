from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from models.cpf_poi import CPFPOIModel
from training.local_train import compute_topk_metrics


StateDict = dict[str, torch.Tensor]


@dataclass
class PersonalizedClientUpdate:
    user_id: int
    num_samples: int
    state_dict: StateDict
    train_loss: float
    prediction_loss: float
    regularization_loss: float


def build_client_loader(
    user_id: int,
    batch_size: int,
    sequence_file: str | Path,
    round_number: int,
) -> DataLoader:
    dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="train",
        sequence_file=sequence_file,
    )

    if len(dataset) == 0:
        raise ValueError(f"User {user_id:03d} has no training samples.")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(42 + int(user_id) * 1000 + int(round_number))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=False,
    )


def build_model_from_state(
    reference_model: CPFPOIModel,
    state_dict: StateDict,
    device: torch.device,
) -> CPFPOIModel:
    model = CPFPOIModel(
        num_pois=reference_model.representation.poi_embedding.num_embeddings,
        poi_coordinates=reference_model.output.poi_coordinates.detach().cpu(),
        poi_embedding_dim=reference_model.representation.poi_embedding.embedding_dim,
        time_embedding_dim=reference_model.representation.temporal_embedding.embedding.embedding_dim,
        hidden_dim=reference_model.representation.gru.gru.hidden_size,
        temporal_decay=reference_model.temporal_spatial.beta,
        spatial_decay=reference_model.temporal_spatial.eta,
    ).to(device)
    model.load_state_dict(state_dict)
    return model


def _prepare_cluster_state(
    cluster_state: StateDict,
    device: torch.device,
) -> StateDict:
    return {
        key: value.to(device)
        for key, value in cluster_state.items()
    }


def _regularization_loss(
    model: CPFPOIModel,
    cluster_state: StateDict,
) -> torch.Tensor:
    total_sq = None
    total_elements = 0

    for name, parameter in model.named_parameters():
        if name not in cluster_state:
            raise KeyError(f"Cluster state missing parameter '{name}'.")

        reference = cluster_state[name]
        if not torch.is_floating_point(reference):
            continue

        diff = parameter - reference
        contribution = torch.sum(diff * diff)
        total_sq = contribution if total_sq is None else total_sq + contribution
        total_elements += parameter.numel()

    if total_sq is None or total_elements == 0:
        return torch.zeros((), device=next(model.parameters()).device)

    # Paper Eq. (13) writes a distance between W and theta. We use the L2
    # distance itself (rather than its square), matching that notation while
    # keeping the loss scale independent of the number of model parameters.
    return torch.sqrt(total_sq + 1e-12)


def train_personalized_client(
    reference_model: CPFPOIModel,
    initial_state: StateDict,
    cluster_state: StateDict,
    user_id: int,
    device: torch.device,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    gamma: float,
    sequence_file: str | Path,
    round_number: int,
) -> PersonalizedClientUpdate:
    if local_epochs < 1:
        raise ValueError("local_epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be > 0")
    if gamma < 0:
        raise ValueError("gamma must be >= 0")

    torch.manual_seed(42 + int(user_id) * 1000 + int(round_number))

    model = build_model_from_state(
        reference_model=reference_model,
        state_dict=initial_state,
        device=device,
    )
    cluster_state_device = _prepare_cluster_state(cluster_state, device)

    loader = build_client_loader(
        user_id=user_id,
        batch_size=batch_size,
        sequence_file=sequence_file,
        round_number=round_number,
    )

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    model.train()
    weighted_total_loss = 0.0
    weighted_prediction_loss = 0.0
    weighted_regularization_loss = 0.0
    total_samples = 0

    for _ in range(local_epochs):
        for (
            poi_ids,
            time_ids,
            timestamps,
            coordinates,
            targets,
        ) in loader:
            poi_ids = poi_ids.to(device)
            time_ids = time_ids.to(device)
            timestamps = timestamps.to(device)
            coordinates = coordinates.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(
                poi_ids=poi_ids,
                time_ids=time_ids,
                timestamps=timestamps,
                coordinates=coordinates,
            )

            prediction_loss = criterion(logits, targets)
            regularization_loss = _regularization_loss(
                model,
                cluster_state_device,
            )
            total_loss = prediction_loss + gamma * regularization_loss

            total_loss.backward()
            optimizer.step()

            n = targets.size(0)
            total_samples += n
            weighted_total_loss += total_loss.item() * n
            weighted_prediction_loss += prediction_loss.item() * n
            weighted_regularization_loss += regularization_loss.item() * n

    if total_samples <= 0:
        raise ValueError("Client training produced no samples.")

    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    return PersonalizedClientUpdate(
        user_id=user_id,
        num_samples=total_samples,
        state_dict=state,
        train_loss=weighted_total_loss / total_samples,
        prediction_loss=weighted_prediction_loss / total_samples,
        regularization_loss=weighted_regularization_loss / total_samples,
    )
