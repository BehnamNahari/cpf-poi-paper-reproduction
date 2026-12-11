from __future__ import annotations

import torch

from clustering.cpf_adaptive_clustering import (
    AdaptiveClusterer,
    build_signatures,
    weighted_state_average,
)


def make_state(offset: float) -> dict[str, torch.Tensor]:
    return {
        "w": torch.tensor([[offset, offset + 1.0], [offset + 2.0, offset + 3.0]]),
        "b": torch.tensor([offset + 4.0, offset + 5.0]),
        "counter": torch.tensor(3, dtype=torch.long),
    }


def main() -> None:
    states = [
        make_state(0.0),
        make_state(0.1),
        make_state(10.0),
        make_state(10.1),
    ]

    signatures = build_signatures(states, budget=16)
    assert signatures.shape[0] == 4
    assert signatures.ndim == 2

    avg = weighted_state_average(
        states[:2],
        torch.tensor([1.0, 3.0]),
    )
    assert torch.allclose(
        avg["w"],
        0.25 * states[0]["w"] + 0.75 * states[1]["w"],
    )
    assert avg["counter"].dtype == torch.long

    clusterer = AdaptiveClusterer(
        num_clusters=2,
        temperature=0.1,
        learning_rate=0.05,
        epochs=10,
        signature_budget=16,
        seed=42,
    )
    result = clusterer.fit(states)

    assert result.assignments.shape == (4,)
    assert result.probabilities.shape == (4, 2)
    assert len(result.cluster_states) == 2
    assert len(result.loss_history) == 10
    assert torch.allclose(
        result.probabilities.sum(dim=1),
        torch.ones(4),
        atol=1e-5,
    )

    # The two nearby pairs should separate under a 2-cluster fit.
    pair_labels = result.assignments.tolist()
    assert pair_labels[0] == pair_labels[1]
    assert pair_labels[2] == pair_labels[3]
    assert pair_labels[0] != pair_labels[2]

    print("CPF adaptive clustering test PASSED")
    print("Assignments:", pair_labels)
    print("Loss:", result.loss_history[0], "->", result.loss_history[-1])


if __name__ == "__main__":
    main()
