import torch

from models.gru import POIGRU


def main():

    print("=" * 70)
    print("GRU Test")
    print("=" * 70)

    batch_size = 20
    sequence_length = 20
    input_dim = 128
    hidden_dim = 512

    # ----------------------------------------
    # Fake input
    # ----------------------------------------

    x = torch.randn(
        batch_size,
        sequence_length,
        input_dim,
    )

    print()
    print("Input shape:", x.shape)

    # ----------------------------------------
    # Model
    # ----------------------------------------

    model = POIGRU(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
    )

    # ----------------------------------------
    # Forward
    # ----------------------------------------

    output = model(x)

    print(
        "Output shape:",
        output.shape,
    )

    # ----------------------------------------
    # Assertions
    # ----------------------------------------

    assert output.shape == (
        batch_size,
        sequence_length,
        hidden_dim,
    )

    assert output.dtype == torch.float32

    assert torch.isfinite(output).all()

    # Check that sequence positions are not
    # all identical.
    assert not torch.allclose(
        output[:, 0, :],
        output[:, -1, :],
    )

    print()
    print("=" * 70)
    print("GRU test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()