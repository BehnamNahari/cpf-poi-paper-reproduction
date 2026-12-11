from __future__ import annotations

import torch

from federated.client import ClientUpdate
from federated.fedavg import fedavg


def main() -> None:
    print("=" * 70)
    print("FedAvg Aggregation Test")
    print("=" * 70)

    update_a = ClientUpdate(
        user_id=0,
        num_samples=10,
        state_dict={
            "weight": torch.tensor([1.0, 2.0]),
            "counter": torch.tensor(5, dtype=torch.long),
        },
        train_loss=1.0,
    )

    update_b = ClientUpdate(
        user_id=1,
        num_samples=30,
        state_dict={
            "weight": torch.tensor([5.0, 6.0]),
            "counter": torch.tensor(7, dtype=torch.long),
        },
        train_loss=2.0,
    )

    result = fedavg([update_a, update_b])

    expected = torch.tensor([4.0, 5.0])
    print("Aggregated weight:", result["weight"])
    print("Expected weight:  ", expected)
    print("Aggregated counter:", result["counter"])

    assert torch.allclose(result["weight"], expected)
    assert result["counter"].dtype == torch.long
    assert result["counter"].item() == 5

    print()
    print("=" * 70)
    print("FedAvg test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
