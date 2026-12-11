# federated/cfl.py

from __future__ import annotations

import gc
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from federated.recovered_client import (
    ClientUpdate,
    train_client_from_global,
)


@dataclass
class CFLRoundResult:
    """Results produced by one CFL communication round."""

    client_ids: list[int]
    mean_update_norm: float
    max_update_norm: float
    similarity_matrix: torch.Tensor
    aggregate_state_dict: dict[str, torch.Tensor]
    num_samples: int
    converged: bool
    round_number: int


def flatten_state_dict_delta(
    reference_state: dict[str, torch.Tensor],
    client_state: dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    Flatten the difference between a client model and the reference model.

    The order of parameters is the same as the reference state's order.
    All values are represented as float32 for similarity calculations.
    """

    if reference_state.keys() != client_state.keys():
        raise ValueError(
            "The reference and client state_dict keys do not match."
        )

    parts: list[torch.Tensor] = []

    for key, reference_value in reference_state.items():
        client_value = client_state[key]

        if reference_value.shape != client_value.shape:
            raise ValueError(
                f"Shape mismatch for state key '{key}': "
                f"reference={tuple(reference_value.shape)}, "
                f"client={tuple(client_value.shape)}"
            )

        if torch.is_floating_point(reference_value):
            delta = (
                client_value.detach().to(device="cpu", dtype=torch.float32)
                - reference_value.detach().to(
                    device="cpu",
                    dtype=torch.float32,
                )
            )
            parts.append(delta.reshape(-1))

        elif torch.is_complex(reference_value):
            raise TypeError(
                f"Complex state tensors are not supported: '{key}'."
            )

        # Integer buffers, such as counters, are not included in the
        # similarity vector.

    if not parts:
        raise ValueError(
            "The model has no floating-point parameters to compare."
        )

    return torch.cat(parts)


def _get_trainable_state_keys(
    state_dict: dict[str, torch.Tensor],
) -> list[str]:
    """Return floating-point state keys in their original order."""

    return [
        key
        for key, value in state_dict.items()
        if torch.is_floating_point(value)
    ]


def _make_aggregate_state(
    reference_state: dict[str, torch.Tensor],
    client_updates: list[ClientUpdate],
    total_samples: int,
) -> dict[str, torch.Tensor]:
    """
    Compute a sample-weighted aggregate of client model states.

    Floating-point values are aggregated as weighted model deltas.
    Non-floating-point buffers remain equal to the reference state.
    """

    if total_samples <= 0:
        raise ValueError("total_samples must be positive.")

    aggregate_state: dict[str, torch.Tensor] = {
        key: value.detach().cpu().clone()
        for key, value in reference_state.items()
    }

    float_keys = _get_trainable_state_keys(reference_state)

    for key in float_keys:
        reference_value = reference_state[key].detach().cpu()
        weighted_delta = torch.zeros_like(
            reference_value,
            dtype=torch.float32,
        )

        for update in client_updates:
            client_value = update.state_dict[key].detach().cpu().to(
                dtype=torch.float32
            )

            if client_value.shape != reference_value.shape:
                raise ValueError(
                    f"Shape mismatch for '{key}' in client "
                    f"{update.user_id}."
                )

            weight = update.num_samples / total_samples

            weighted_delta.add_(
                client_value - reference_value.to(dtype=torch.float32),
                alpha=weight,
            )

        aggregate_state[key] = (
            reference_value.to(dtype=torch.float32) + weighted_delta
        ).to(dtype=reference_state[key].dtype)

    return aggregate_state


def compute_similarity_matrix_memmap(
    delta_memmap: np.ndarray,
    chunk_size: int = 250_000,
) -> torch.Tensor:
    """
    Compute pairwise cosine similarity between client-update vectors.

    Parameters
    ----------
    delta_memmap:
        A two-dimensional array with shape (num_clients, num_parameters).
    chunk_size:
        Number of parameter columns processed per chunk.

    Returns
    -------
    torch.Tensor
        A symmetric cosine-similarity matrix of shape (N, N).
    """

    if delta_memmap.ndim != 2:
        raise ValueError(
            "delta_memmap must be a two-dimensional array."
        )

    num_clients, num_parameters = delta_memmap.shape

    if num_clients < 2:
        raise ValueError(
            "At least two clients are required to compute similarities."
        )

    if num_parameters == 0:
        raise ValueError("Client update vectors cannot be empty.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    # Each client vector is normalized using its complete L2 norm.
    norms_squared = np.zeros(num_clients, dtype=np.float64)

    for start in range(0, num_parameters, chunk_size):
        end = min(start + chunk_size, num_parameters)

        chunk = np.asarray(
            delta_memmap[:, start:end],
            dtype=np.float64,
        )

        norms_squared += np.einsum(
            "ij,ij->i",
            chunk,
            chunk,
            optimize=True,
        )

    norms = np.sqrt(norms_squared)
    norms[norms < 1e-12] = 1e-12

    similarity = np.zeros(
        (num_clients, num_clients),
        dtype=np.float32,
    )

    # Accumulate the dot products in chunks to avoid constructing a
    # second full-sized copy of the client-update matrix.
    for start in range(0, num_parameters, chunk_size):
        end = min(start + chunk_size, num_parameters)

        chunk = np.asarray(
            delta_memmap[:, start:end],
            dtype=np.float32,
        )

        similarity += chunk @ chunk.T

        del chunk

    denominator = norms[:, None] * norms[None, :]
    similarity = similarity.astype(np.float64) / denominator

    np.clip(similarity, -1.0, 1.0, out=similarity)

    # A zero update vector has no meaningful cosine direction.
    # Give zero-vector pairs a similarity of zero, except on the diagonal.
    zero_norms = norms_squared < 1e-24

    if np.any(zero_norms):
        similarity[zero_norms, :] = 0.0
        similarity[:, zero_norms] = 0.0

    np.fill_diagonal(similarity, 1.0)

    return torch.from_numpy(similarity.astype(np.float32))


def optimal_bipartition(
    similarity_matrix: torch.Tensor | np.ndarray,
    client_ids: Sequence[int] | None = None,
) -> tuple[list[int], list[int]]:
    """
    Partition clients into two non-empty groups using a maximum spanning
    tree of the pairwise similarity graph.

    The lowest-weight edge in the maximum spanning tree is removed;
    the two resulting connected components form the two groups.

    If client_ids is provided, the returned groups contain those IDs.
    Otherwise, they contain matrix indices.
    """

    if isinstance(similarity_matrix, torch.Tensor):
        matrix = similarity_matrix.detach().cpu().numpy()
    else:
        matrix = np.asarray(similarity_matrix)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            "similarity_matrix must be a square matrix."
        )

    num_clients = matrix.shape[0]

    if num_clients < 2:
        raise ValueError(
            "At least two clients are required for bipartition."
        )

    if client_ids is None:
        ids = list(range(num_clients))
    else:
        ids = [int(client_id) for client_id in client_ids]

        if len(ids) != num_clients:
            raise ValueError(
                "The number of client IDs must match the similarity matrix."
            )

        if len(set(ids)) != len(ids):
            raise ValueError("client_ids must be unique.")

    # Build a maximum spanning tree using Kruskal's algorithm.
    edges: list[tuple[float, int, int]] = []

    for i in range(num_clients):
        for j in range(i + 1, num_clients):
            weight = float(matrix[i, j])

            if np.isfinite(weight):
                edges.append((weight, i, j))

    edges.sort(key=lambda edge: edge[0], reverse=True)

    parent = list(range(num_clients))
    rank = [0] * num_clients

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> bool:
        root_left = find(left)
        root_right = find(right)

        if root_left == root_right:
            return False

        if rank[root_left] < rank[root_right]:
            parent[root_left] = root_right
        elif rank[root_left] > rank[root_right]:
            parent[root_right] = root_left
        else:
            parent[root_right] = root_left
            rank[root_left] += 1

        return True

    tree_edges: list[tuple[float, int, int]] = []

    for weight, left, right in edges:
        if union(left, right):
            tree_edges.append((weight, left, right))

            if len(tree_edges) == num_clients - 1:
                break

    if len(tree_edges) != num_clients - 1:
        raise RuntimeError(
            "Could not construct a spanning tree from the similarity matrix."
        )

    # Removing the weakest edge of the maximum spanning tree creates
    # two connected components.
    weakest_edge_index = min(
        range(len(tree_edges)),
        key=lambda index: tree_edges[index][0],
    )

    remaining_edges = [
        edge
        for index, edge in enumerate(tree_edges)
        if index != weakest_edge_index
    ]

    adjacency: list[list[int]] = [
        [] for _ in range(num_clients)
    ]

    for _, left, right in remaining_edges:
        adjacency[left].append(right)
        adjacency[right].append(left)

    visited = [False] * num_clients
    groups: list[list[int]] = []

    for start in range(num_clients):
        if visited[start]:
            continue

        stack = [start]
        visited[start] = True
        component: list[int] = []

        while stack:
            node = stack.pop()
            component.append(node)

            for neighbor in adjacency[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    stack.append(neighbor)

        groups.append(component)

    if len(groups) != 2 or not groups[0] or not groups[1]:
        raise RuntimeError(
            "Bipartition did not produce exactly two non-empty groups."
        )

    group_a = [ids[index] for index in groups[0]]
    group_b = [ids[index] for index in groups[1]]

    return group_a, group_b


def run_cfl_round(
    global_model: torch.nn.Module,
    client_ids: list[int],
    device: torch.device,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    round_number: int,
    convergence_threshold: float,
    similarity_chunk_size: int = 250_000,
    sequence_file: str | Path | None = None,
) -> CFLRoundResult:
    """
    Train selected clients locally, aggregate their models, and determine
    whether the current CFL cluster has converged.

    sequence_file is required because client training must use the
    selected recovered-sequence dataset rather than a default dataset.
    """

    if not client_ids:
        raise ValueError("client_ids cannot be empty.")

    if len(set(client_ids)) != len(client_ids):
        raise ValueError("client_ids must be unique.")

    if sequence_file is None:
        raise ValueError(
            "sequence_file is required. Pass the intended recovered "
            "sequence dataset to run_cfl_round()."
        )

    sequence_path = Path(sequence_file)

    if not sequence_path.is_file():
        raise FileNotFoundError(
            f"Sequence dataset was not found: {sequence_path}"
        )

    if local_epochs <= 0:
        raise ValueError("local_epochs must be positive.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if convergence_threshold < 0:
        raise ValueError("convergence_threshold cannot be negative.")

    if similarity_chunk_size <= 0:
        raise ValueError("similarity_chunk_size must be positive.")

    # Use a CPU copy as the stable reference for calculating client deltas.
    reference_state: dict[str, torch.Tensor] = {
        key: value.detach().cpu().clone()
        for key, value in global_model.state_dict().items()
    }

    client_updates: list[ClientUpdate] = []
    client_update_norms: list[float] = []
    total_samples = 0

    temporary_path: str | None = None
    delta_memmap: np.memmap | None = None

    try:
        print(
            f"[CFL] Round {round_number}: training "
            f"{len(client_ids)} clients"
        )

        # Train each client from the same reference global model.
        # Do not pass round_number to train_client_from_global unless that
        # function's declared signature explicitly supports it.
        for position, user_id in enumerate(client_ids, start=1):
            print(
                f"[CFL] Client {user_id:03d} "
                f"({position}/{len(client_ids)})"
            )

            update = train_client_from_global(
                global_model=global_model,
                user_id=user_id,
                device=device,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                sequence_file=sequence_path,
            )

            if update.num_samples <= 0:
                raise ValueError(
                    f"Client {user_id} returned no training samples."
                )

            if update.user_id != user_id:
                raise ValueError(
                    f"Expected update from client {user_id}, "
                    f"received update from client {update.user_id}."
                )

            client_updates.append(update)
            total_samples += update.num_samples

            delta_vector = flatten_state_dict_delta(
                reference_state=reference_state,
                client_state=update.state_dict,
            )

            update_norm = float(
                torch.linalg.vector_norm(delta_vector).item()
            )
            client_update_norms.append(update_norm)

            del delta_vector

        if total_samples <= 0:
            raise ValueError(
                "The selected clients returned zero total training samples."
            )

        mean_update_norm = float(np.mean(client_update_norms))
        max_update_norm = float(np.max(client_update_norms))

        # FedAvg-style sample-weighted model aggregation.
        aggregate_state = _make_aggregate_state(
            reference_state=reference_state,
            client_updates=client_updates,
            total_samples=total_samples,
        )

        global_model.load_state_dict(aggregate_state, strict=True)
        global_model.to(device)

        converged = mean_update_norm < convergence_threshold

        print(
            f"[CFL] Round {round_number} | "
            f"mean_update_norm={mean_update_norm:.6f} | "
            f"max_update_norm={max_update_norm:.6f} | "
            f"threshold={convergence_threshold:.6f} | "
            f"converged={converged}"
        )

        # Similarities are needed for splitting only after convergence.
        similarity_matrix = torch.empty((0, 0), dtype=torch.float32)

        if converged and len(client_updates) >= 2:
            first_delta = flatten_state_dict_delta(
                reference_state=reference_state,
                client_state=client_updates[0].state_dict,
            )
            vector_size = first_delta.numel()
            del first_delta

            fd, temporary_path = tempfile.mkstemp(
                prefix="cfl_client_deltas_",
                suffix=".dat",
            )
            os.close(fd)

            delta_memmap = np.memmap(
                temporary_path,
                dtype=np.float32,
                mode="w+",
                shape=(len(client_updates), vector_size),
            )

            for row, update in enumerate(client_updates):
                delta_vector = flatten_state_dict_delta(
                    reference_state=reference_state,
                    client_state=update.state_dict,
                )

                if delta_vector.numel() != vector_size:
                    raise ValueError(
                        "Client update vectors have inconsistent lengths."
                    )

                delta_memmap[row, :] = delta_vector.numpy()
                del delta_vector

            delta_memmap.flush()

            similarity_matrix = compute_similarity_matrix_memmap(
                delta_memmap,
                chunk_size=similarity_chunk_size,
            )

        return CFLRoundResult(
            client_ids=list(client_ids),
            mean_update_norm=mean_update_norm,
            max_update_norm=max_update_norm,
            similarity_matrix=similarity_matrix,
            aggregate_state_dict={
                key: value.detach().cpu().clone()
                for key, value in global_model.state_dict().items()
            },
            num_samples=total_samples,
            converged=converged,
            round_number=round_number,
        )

    finally:
        if delta_memmap is not None:
            try:
                delta_memmap.flush()
            except Exception:
                pass

            del delta_memmap

        gc.collect()

        if temporary_path is not None:
            try:
                os.remove(temporary_path)
            except FileNotFoundError:
                pass
            except PermissionError:
                # On Windows, the memory-mapped file can remain locked briefly.
                pass


def save_cfl_cluster_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    cluster_id: int,
    client_ids: list[int],
    round_number: int,
    mean_update_norm: float,
    max_update_norm: float,
    converged: bool = True,
) -> None:
    """Save a cluster model and its convergence metadata."""

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    convergence_status = (
        "converged" if converged else "max_rounds_reached"
    )

    torch.save(
        {
            "cluster_id": int(cluster_id),
            "client_ids": [int(client_id) for client_id in client_ids],
            "round": int(round_number),
            "mean_update_norm": float(mean_update_norm),
            "max_update_norm": float(max_update_norm),
            "converged": bool(converged),
            "convergence_status": convergence_status,
            "model_state_dict": {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            },
        },
        checkpoint_path,
    )

