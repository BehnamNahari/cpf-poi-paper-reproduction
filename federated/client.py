from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.func import functional_call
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
    round_number: int = 0,
) -> DataLoader:

    dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="train",
    )

    if len(dataset) == 0:
        raise ValueError(
            f"User {user_id:03d} has no training samples."
        )

    # Reproducible per-round shuffle: each client sees a different
    # deterministic batch order in each communication round.
    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(
        42 + int(user_id) * 1000 + int(round_number)
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
        num_workers=0,
        pin_memory=False,
    )


def _build_local_model(
    global_model: CPFPOIModel,
    device: torch.device,
) -> CPFPOIModel:
    """
    Build a local model with exactly the same architecture
    as the current global model.
    """

    poi_embedding = (
        global_model.representation.poi_embedding.embedding
    )

    temporal_embedding = (
        global_model.representation.temporal_embedding.embedding
    )

    model = CPFPOIModel(
        num_pois=poi_embedding.num_embeddings,
        poi_coordinates=(
            global_model.output.poi_coordinates
            .detach()
            .cpu()
        ),
        poi_embedding_dim=poi_embedding.embedding_dim,
        time_embedding_dim=temporal_embedding.embedding_dim,
        hidden_dim=(
            global_model.representation.gru.gru.hidden_size
        ),
        temporal_decay=global_model.temporal_spatial.beta,
        spatial_decay=global_model.temporal_spatial.eta,
    ).to(device)

    model.load_state_dict(
        global_model.state_dict()
    )

    return model


def _forward_from_batch(
    model: CPFPOIModel,
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:

    (
        poi_ids,
        time_ids,
        timestamps,
        coordinates,
        targets,
    ) = batch

    poi_ids = poi_ids.to(device)
    time_ids = time_ids.to(device)
    timestamps = timestamps.to(device)
    coordinates = coordinates.to(device)
    targets = targets.to(device)

    logits = model(
        poi_ids=poi_ids,
        time_ids=time_ids,
        timestamps=timestamps,
        coordinates=coordinates,
    )

    return logits, targets


def train_client_from_global(
    global_model: CPFPOIModel,
    user_id: int,
    device: torch.device,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    round_number: int = 0,
) -> ClientUpdate:

    model = _build_local_model(
        global_model=global_model,
        device=device,
    )

    loader = build_client_loader(
        user_id=user_id,
        batch_size=batch_size,
        round_number=round_number,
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


def train_client_perfedavg_from_global(
    global_model: CPFPOIModel,
    user_id: int,
    device: torch.device,
    local_epochs: int,
    batch_size: int,
    inner_learning_rate: float,
    meta_learning_rate: float,
) -> ClientUpdate:
    """
    First-Order Per-FedAvg (FO-MAML).

    For each local step:

        1. Adapt the current model with a support batch:
               w' = w - alpha * grad(L_support)

        2. Evaluate a query batch using w'.

        3. Compute the query gradient with respect to w'.

        4. Ignore the Hessian term and update the base model:
               w = w - beta * grad(L_query, w')

    The final local model is sent to the server.
    """

    torch.manual_seed(
        42 + int(user_id)
    )

    model = _build_local_model(
        global_model=global_model,
        device=device,
    )

    dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="train",
    )

    if len(dataset) == 0:
        raise ValueError(
            f"User {user_id:03d} has no training samples."
        )

    # Two independent loaders:
    #
    # support_loader -> inner/adaptation step
    # query_loader   -> meta/query step
    #
    # They use different shuffles so that, whenever enough
    # samples exist, support and query batches are different.
    support_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    query_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    criterion = torch.nn.CrossEntropyLoss()

    model.train()

    total_query_loss = 0.0
    total_steps = 0

    for _ in range(local_epochs):

        for support_batch, query_batch in zip(
            support_loader,
            query_loader,
        ):

            # -------------------------------------------------
            # Base parameters w
            # -------------------------------------------------

            base_parameters = dict(
                model.named_parameters()
            )

            parameter_values = tuple(
                base_parameters.values()
            )

            # -------------------------------------------------
            # Step 1:
            # Inner adaptation
            #
            # w' = w - alpha * grad(L_support)
            # -------------------------------------------------

            support_logits, support_targets = (
                _forward_from_batch(
                    model=model,
                    batch=support_batch,
                    device=device,
                )
            )

            support_loss = criterion(
                support_logits,
                support_targets,
            )

            support_grads = torch.autograd.grad(
                support_loss,
                parameter_values,
                create_graph=False,
                allow_unused=True,
            )

            adapted_parameters: dict[
                str, torch.Tensor
            ] = {}

            for (
                (name, parameter),
                gradient,
            ) in zip(
                base_parameters.items(),
                support_grads,
            ):

                if gradient is None:
                    adapted_parameters[name] = (
                        parameter
                    )
                else:
                    adapted_parameters[name] = (
                        parameter
                        - inner_learning_rate * gradient
                    )

            # -------------------------------------------------
            # Step 2:
            # Query loss on adapted model
            # -------------------------------------------------

            (
                query_poi_ids,
                query_time_ids,
                query_timestamps,
                query_coordinates,
                query_targets,
            ) = query_batch

            query_poi_ids = query_poi_ids.to(device)
            query_time_ids = query_time_ids.to(device)
            query_timestamps = query_timestamps.to(device)
            query_coordinates = query_coordinates.to(device)
            query_targets = query_targets.to(device)

            buffers = dict(
                model.named_buffers()
            )

            query_logits = functional_call(
                model,
                (
                    adapted_parameters,
                    buffers,
                ),
                args=(
                    query_poi_ids,
                    query_time_ids,
                    query_timestamps,
                    query_coordinates,
                ),
            )

            query_loss = criterion(
                query_logits,
                query_targets,
            )

            # -------------------------------------------------
            # Step 3:
            # Query gradient with respect to adapted model
            #
            # FO-MAML:
            # ignore d(w')/d(w), i.e. Hessian term.
            # -------------------------------------------------

            adapted_values = tuple(
                adapted_parameters.values()
            )

            query_grads = torch.autograd.grad(
                query_loss,
                adapted_values,
                create_graph=False,
                allow_unused=True,
            )

            # -------------------------------------------------
            # Step 4:
            # Meta update of base model
            #
            # w <- w - beta * query_gradient
            # -------------------------------------------------

            with torch.no_grad():

                for (
                    (name, parameter),
                    gradient,
                ) in zip(
                    base_parameters.items(),
                    query_grads,
                ):

                    if gradient is not None:

                        parameter.sub_(
                            meta_learning_rate
                            * gradient
                        )

            total_query_loss += (
                query_loss.detach().item()
            )

            total_steps += 1

    if total_steps == 0:
        raise RuntimeError(
            f"PerFedAvg produced zero local steps "
            f"for client {user_id:03d}."
        )

    train_loss = (
        total_query_loss / total_steps
    )

    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    return ClientUpdate(
        user_id=user_id,
        num_samples=len(dataset),
        state_dict=state,
        train_loss=train_loss,
    )