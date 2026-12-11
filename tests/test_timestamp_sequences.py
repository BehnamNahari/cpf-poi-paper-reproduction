import numpy as np


def main():

    from datasets.geolife import SEQUENCE_FILE

    print("=" * 70)
    print("Timestamp Sequence File Test")
    print("=" * 70)

    data = np.load(SEQUENCE_FILE)

    print()
    print("Keys:")
    print(data.files)

    assert "timestamp_sequences" in data.files

    timestamps = data["timestamp_sequences"]

    print()
    print(
        "Timestamp sequence shape:",
        timestamps.shape,
    )

    assert timestamps.ndim == 2
    assert timestamps.shape[1] == 20
    assert np.isfinite(timestamps).all()

    print()
    print("First sequence timestamps:")
    print(timestamps[0])

    print()
    print("=" * 70)
    print("Timestamp sequence test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
