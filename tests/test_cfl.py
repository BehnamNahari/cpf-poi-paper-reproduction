from __future__ import annotations

import torch

from federated.cfl import (
    compute_similarity_matrix_memmap,
    optimal_bipartition,
)


def main() -> None:

    print("=" * 70)
    print("CFL Utility Test")
    print("=" * 70)

    torch.manual_seed(42)

    # ---------------------------------------------------------
    # Similarity matrix test
    # ---------------------------------------------------------

    vectors = torch.randn(
        4,
        16,
    )

    similarity = compute_similarity_matrix_memmap(vectors.numpy())

    assert similarity.shape == (
        4,
        4,
    )

    assert torch.isfinite(
        similarity
    ).all()

    diagonal = torch.diagonal(
        similarity
    )

    assert torch.allclose(
        diagonal,
        torch.ones_like(
            diagonal
        ),
        atol=1e-5,
    )

    assert torch.allclose(
        similarity,
        similarity.T,
        atol=1e-5,
    )

    # ---------------------------------------------------------
    # Optimal bipartition test
    # ---------------------------------------------------------

    test_similarity = torch.tensor(
        [
            [1.0, 0.95, 0.10, 0.05],
            [0.95, 1.0, 0.08, 0.02],
            [0.10, 0.08, 1.0, 0.94],
            [0.05, 0.02, 0.94, 1.0],
        ]
    )

    c1, c2 = optimal_bipartition(
        test_similarity
    )

    left = set(c1)
    right = set(c2)

    assert left.isdisjoint(right)

    assert left | right == {
        0,
        1,
        2,
        3,
    }

    # Expected structure:
    # {0, 1} and {2, 3}
    assert (
        left == {0, 1}
        and right == {2, 3}
    ) or (
        left == {2, 3}
        and right == {0, 1}
    )

    print()
    print(
        f"Similarity matrix shape: "
        f"{similarity.shape}"
    )

    print(
        f"Partition 1: {c1}"
    )

    print(
        f"Partition 2: {c2}"
    )

    print()
    print("=" * 70)
    print("CFL utility test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()