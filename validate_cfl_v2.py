from pathlib import Path
import torch
from datasets.geolife import GeoLifeClientDataset
from training.cfl_train import build_model

root = Path.cwd()
sequence_file = root / "data/noisy/geolife/sequences/geolife_distance_recovered_sequences_v2.npz"
checkpoint_file = root / "checkpoints/fedavg/distance_recovered_v2/round_010.pt"

print("=== 1. Dataset validation ===")
for user_id in [0, 1, 2]:
    dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="train",
        sequence_file=sequence_file,
    )
    print(f"User {user_id:03d}: {len(dataset)} samples")

    if len(dataset) > 0:
        poi_seq, time_seq, timestamps, coords, target = dataset[0]
        print(
            "  shapes:",
            tuple(poi_seq.shape),
            tuple(time_seq.shape),
            tuple(timestamps.shape),
            tuple(coords.shape),
            "target =", target.item(),
        )

print("\n=== 2. Checkpoint compatibility ===")
checkpoint = torch.load(
    checkpoint_file,
    map_location="cpu",
    weights_only=False,
)
if "model_state_dict" not in checkpoint:
    raise KeyError("Checkpoint does not contain model_state_dict.")

model = build_model()
model.load_state_dict(checkpoint["model_state_dict"], strict=True)

print("Model/checkpoint compatibility: PASS")
print("Checkpoint round:", checkpoint.get("round", "not recorded"))
print("Checkpoint label:", checkpoint.get("label", "not recorded"))
print("\nVALIDATION PASSED")
