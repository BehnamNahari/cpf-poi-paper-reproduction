from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

StateDict = dict[str, torch.Tensor]


@dataclass
class ClusterResult:
    assignments: torch.Tensor
    probabilities: torch.Tensor
    gating_logits: torch.Tensor
    cluster_states: list[StateDict]
    loss_history: list[float]



def clone_state_dict(state: StateDict) -> StateDict:
    return {
        key: value.detach().cpu().clone()
        for key, value in state.items()
    }



def _floating_keys(state: StateDict) -> list[str]:
    return [
        key
        for key, value in state.items()
        if torch.is_floating_point(value) or torch.is_complex(value)
    ]



def _sample_count(numel: int, total_budget: int, total_numel: int) -> int:
    if numel <= 0:
        return 0
    raw = int(round(total_budget * numel / max(total_numel, 1)))
    return max(1, min(numel, raw))



def state_signature(
    state: StateDict,
    budget: int = 8192,
) -> torch.Tensor:
    """
    Build a deterministic, memory-safe signature of a full model state.

    The paper clusters model parameters. Holding all 124 full models in one
    stacked tensor is expensive on a 16 GB machine, so the clustering
    objective is evaluated on a deterministic stratified sample of weights.
    Cluster models themselves remain full state_dicts and are used for the
    personalization regularizer.
    """
    if budget < 1:
        raise ValueError("budget must be >= 1")

    keys = _floating_keys(state)
    if not keys:
        raise ValueError("State dict contains no floating-point parameters.")

    total_numel = sum(int(state[key].numel()) for key in keys)
    pieces: list[torch.Tensor] = []

    for key in keys:
        flat = state[key].detach().cpu().reshape(-1).float()
        count = _sample_count(flat.numel(), budget, total_numel)
        if count == 0:
            continue

        if count == flat.numel():
            sampled = flat
        else:
            indices = torch.linspace(
                0,
                flat.numel() - 1,
                steps=count,
                dtype=torch.long,
            )
            sampled = flat[indices]

        pieces.append(sampled)

    signature = torch.cat(pieces)

    return signature



def build_signatures(
    states: Iterable[StateDict],
    budget: int = 8192,
) -> torch.Tensor:
    signatures = [state_signature(state, budget=budget) for state in states]
    if not signatures:
        raise ValueError("At least one client state is required.")

    matrix = torch.stack(signatures, dim=0)

    # Standardize each sampled parameter position across clients. This keeps
    # inter-client differences while preventing one weight coordinate from
    # dominating purely because of its numeric scale.
    mean = matrix.mean(dim=0, keepdim=True)
    std = matrix.std(dim=0, unbiased=False, keepdim=True)
    matrix = (matrix - mean) / std.clamp_min(1e-8)
    return matrix



def weighted_state_average(
    states: list[StateDict],
    weights: torch.Tensor,
    reference: StateDict | None = None,
) -> StateDict:
    if not states:
        raise ValueError("Cannot average an empty state list.")
    if weights.ndim != 1 or weights.numel() != len(states):
        raise ValueError("weights must have one value per state.")

    weights = weights.detach().cpu().float()
    weight_sum = float(weights.sum().item())
    if weight_sum <= 1e-12:
        if reference is None:
            return clone_state_dict(states[0])
        return clone_state_dict(reference)

    weights = weights / weight_sum
    output: StateDict = {}

    ref = states[0]
    for key, ref_value in ref.items():
        if not (
            torch.is_floating_point(ref_value)
            or torch.is_complex(ref_value)
        ):
            output[key] = ref_value.detach().cpu().clone()
            continue

        value = torch.zeros_like(ref_value, device="cpu")
        for state, weight in zip(states, weights.tolist()):
            value.add_(state[key].detach().cpu(), alpha=float(weight))
        output[key] = value

    return output


class AdaptiveClusterer:
    """
    CPF-POI-style adaptive clustering with Gumbel-Softmax gating.

    Paper-aligned settings:
        initial clustering LR = 8e-2
        Gumbel temperature     = 1e-2
        K                       = 10
        clustering epochs       = 15 per FL iteration

    The source paper clearly defines model-to-cluster distance and the
    Gumbel-Softmax gating. The PDF's extracted pairwise-similarity expression
    is not sufficiently unambiguous to reproduce literally, so this module
    uses the differentiable model-to-cluster term as the clustering objective.
    """

    def __init__(
        self,
        num_clusters: int = 10,
        temperature: float = 1e-2,
        learning_rate: float = 8e-2,
        epochs: int = 15,
        signature_budget: int = 8192,
        seed: int = 42,
    ) -> None:
        if num_clusters < 1:
            raise ValueError("num_clusters must be >= 1")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if signature_budget < 1:
            raise ValueError("signature_budget must be >= 1")

        self.num_clusters = num_clusters
        self.temperature = temperature
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.signature_budget = signature_budget
        self.seed = seed

        self.gating_logits: torch.Tensor | None = None

    def _initialize_logits(self, num_clients: int) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)

        # The released implementation initializes the gating probabilities
        # from equal values, then applies Gumbel-Softmax. Equal logits give a
        # symmetric starting point while the Gumbel perturbation breaks ties.
        return torch.full(
            (num_clients, self.num_clusters),
            20.0,
            dtype=torch.float32,
            device="cpu",
            requires_grad=True,
        )

    @staticmethod
    def _soft_cluster_centroids(
        signatures: torch.Tensor,
        probabilities: torch.Tensor,
    ) -> torch.Tensor:
        # signatures: [N, D], probabilities: [N, K]
        mass = probabilities.sum(dim=0).clamp_min(1e-8)  # [K]
        centroids = probabilities.transpose(0, 1) @ signatures  # [K, D]
        centroids = centroids / mass.unsqueeze(1)
        return centroids

    @staticmethod
    def _clustering_loss(
        signatures: torch.Tensor,
        probabilities: torch.Tensor,
        centroids: torch.Tensor,
    ) -> torch.Tensor:
        distances = torch.cdist(
            signatures,
            centroids,
            p=2,
        ).pow(2)
        weighted = probabilities * distances
        return weighted.sum() / signatures.size(0)

    def fit_from_signatures(
        self,
        signatures: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[float]]:
        if signatures.ndim != 2:
            raise ValueError("signatures must have shape [num_clients, signature_dim].")

        num_clients = signatures.size(0)
        if num_clients == 0:
            raise ValueError("At least one client signature is required.")

        torch.manual_seed(self.seed)

        if self.gating_logits is None or self.gating_logits.shape != (
            num_clients,
            self.num_clusters,
        ):
            self.gating_logits = self._initialize_logits(num_clients)
        else:
            self.gating_logits = self.gating_logits.detach().cpu().clone().requires_grad_(True)

        signatures = signatures.detach().cpu().float()

        optimizer = torch.optim.Adam(
            [self.gating_logits],
            lr=self.learning_rate,
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=0.95,
        )

        loss_history: list[float] = []
        final_probabilities = None

        for _ in range(self.epochs):
            optimizer.zero_grad(set_to_none=True)

            probabilities = F.gumbel_softmax(
                self.gating_logits,
                tau=self.temperature,
                hard=False,
                dim=1,
            )

            centroids = self._soft_cluster_centroids(
                signatures=signatures,
                probabilities=probabilities,
            )

            loss = self._clustering_loss(
                signatures=signatures,
                probabilities=probabilities,
                centroids=centroids,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_([self.gating_logits], max_norm=10.0)
            optimizer.step()
            scheduler.step()

            loss_history.append(float(loss.item()))
            final_probabilities = probabilities.detach().cpu()

        assert final_probabilities is not None
        final_logits = self.gating_logits.detach().cpu()
        assignments = final_logits.argmax(dim=1)
        return assignments, final_probabilities, final_logits, loss_history

    def fit(
        self,
        client_states: list[StateDict],
        previous_cluster_states: list[StateDict] | None = None,
    ) -> ClusterResult:
        if not client_states:
            raise ValueError("At least one client state is required.")

        signatures = build_signatures(
            client_states,
            budget=self.signature_budget,
        )

        assignments, probabilities, gating_logits, loss_history = self.fit_from_signatures(
            signatures
        )

        cluster_states = self.build_cluster_states(
            client_states=client_states,
            assignments=assignments,
            probabilities=probabilities,
            previous_cluster_states=previous_cluster_states,
        )

        return ClusterResult(
            assignments=assignments,
            probabilities=probabilities,
            gating_logits=gating_logits,
            cluster_states=cluster_states,
            loss_history=loss_history,
        )

    def build_cluster_states(
        self,
        client_states: list[StateDict],
        assignments: torch.Tensor,
        probabilities: torch.Tensor | None = None,
        previous_cluster_states: list[StateDict] | None = None,
    ) -> list[StateDict]:
        if assignments.ndim != 1 or assignments.numel() != len(client_states):
            raise ValueError("assignments must contain one cluster id per client.")

        if probabilities is not None:
            if probabilities.shape != (len(client_states), self.num_clusters):
                raise ValueError("probabilities shape mismatch.")
        elif previous_cluster_states is None:
            probabilities = torch.zeros(
                len(client_states),
                self.num_clusters,
                dtype=torch.float32,
            )
            probabilities[torch.arange(len(client_states)), assignments] = 1.0

        clusters: list[StateDict] = []

        for cluster_id in range(self.num_clusters):
            member_indices = [
                i
                for i, assignment in enumerate(assignments.tolist())
                if assignment == cluster_id
            ]

            if not member_indices:
                if previous_cluster_states is not None and cluster_id < len(previous_cluster_states):
                    clusters.append(clone_state_dict(previous_cluster_states[cluster_id]))
                else:
                    clusters.append(clone_state_dict(client_states[0]))
                continue

            if probabilities is None:
                weights = torch.ones(len(member_indices), dtype=torch.float32)
            else:
                weights = probabilities[member_indices, cluster_id]

            member_states = [client_states[i] for i in member_indices]
            reference = (
                previous_cluster_states[cluster_id]
                if previous_cluster_states is not None and cluster_id < len(previous_cluster_states)
                else None
            )

            clusters.append(
                weighted_state_average(
                    states=member_states,
                    weights=weights,
                    reference=reference,
                )
            )

        return clusters
