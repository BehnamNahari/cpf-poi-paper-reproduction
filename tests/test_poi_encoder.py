import numpy as np

from datasets.poi_encoder import POIEncoder


def main():
    encoder = POIEncoder()

    print("Number of POIs:", encoder.num_pois)

    assert encoder.num_pois == 23523

    # Take first few original POI IDs
    original_ids = np.array([
        encoder.index_to_id[0],
        encoder.index_to_id[1],
        encoder.index_to_id[2],
    ])

    print()
    print("Original POI IDs:")
    print(original_ids)

    # Encode
    encoded = encoder.encode(original_ids)

    print()
    print("Encoded indices:")
    print(encoded)

    # Decode
    decoded = encoder.decode(encoded)

    print()
    print("Decoded POI IDs:")
    print(decoded)

    # Coordinates
    coordinates = encoder.get_coordinates(encoded)

    print()
    print("Coordinates:")
    print(coordinates)

    # Checks
    assert np.array_equal(
        encoded,
        np.array([0, 1, 2]),
    )

    assert np.array_equal(
        decoded,
        original_ids,
    )

    assert coordinates.shape == (3, 2)

    assert np.isfinite(coordinates).all()

    print()
    print("=" * 60)
    print("POI Encoder test PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()